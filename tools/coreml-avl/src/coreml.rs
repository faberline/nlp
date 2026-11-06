use std::{
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, ensure};
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL, ns_string};

pub struct Encoder(Retained<MLModel>);

impl Encoder {
    pub fn load(path: &Path, units: MLComputeUnits) -> Result<Self> {
        let path = path
            .canonicalize()
            .context("locate compiled Core ML model")?;
        let url = NSURL::from_file_path(path).context("invalid model URL")?;
        // The configuration and URL are retained for the duration of the load.
        unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(units);
            MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
                .map(Self)
                .map_err(native_error)
        }
    }

    pub fn predict(&self, input: &MLDictionaryFeatureProvider) -> Result<(Vec<f32>, Duration)> {
        autoreleasepool(|_| {
            let start = Instant::now();
            // Both the model and the provider stay live through the synchronous call.
            let output = unsafe {
                self.0
                    .predictionFromFeatures_error(ProtocolObject::from_ref(input))
            }
            .map_err(native_error)?;
            let elapsed = start.elapsed();
            // Core ML describes the result as a multi-array for the "embedding" feature.
            let embedding = unsafe {
                output
                    .featureValueForName(ns_string!("embedding"))
                    .and_then(|value| value.multiArrayValue())
            }
            .context("Core ML result has no embedding")?;
            let count = unsafe { embedding.count() };
            ensure!(count == 512, "unexpected embedding size {count}");
            let values = (0..count)
                .map(|index| {
                    // The index is bounded by the array's element count.
                    unsafe { embedding.objectAtIndexedSubscript(index) }.as_f32()
                })
                .collect();
            Ok((values, elapsed))
        })
    }
}

pub fn input(tokens: &[i32], mask: &[i32]) -> Result<Retained<MLDictionaryFeatureProvider>> {
    let ids = array(tokens)?;
    let mask = array(mask)?;
    // The dictionary contains the model's two named MLFeatureValues.
    unsafe {
        let ids = MLFeatureValue::featureValueWithMultiArray(&ids);
        let mask = MLFeatureValue::featureValueWithMultiArray(&mask);
        let dictionary = NSDictionary::<NSString, AnyObject>::from_slices(
            &[ns_string!("input_ids"), ns_string!("attention_mask")],
            &[&ids, &mask],
        );
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dictionary,
        )
        .map_err(native_error)
    }
}

fn array(values: &[i32]) -> Result<Retained<MLMultiArray>> {
    let shape =
        NSArray::from_retained_slice(&[NSNumber::new_usize(1), NSNumber::new_usize(values.len())]);
    // Core ML allocates exactly one Int32 element per input value.
    let array = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &shape,
            MLMultiArrayDataType::Int32,
        )
    }
    .map_err(native_error)?;
    for (index, value) in values.iter().enumerate() {
        // Each index belongs to the array created above.
        unsafe { array.setObject_atIndexedSubscript(&NSNumber::new_i32(*value), index as isize) };
    }
    Ok(array)
}

fn native_error(error: Retained<NSError>) -> anyhow::Error {
    anyhow!("{}", error.localizedDescription())
}
