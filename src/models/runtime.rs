use std::path::Path;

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

pub(super) struct Model(Retained<MLModel>);

impl Model {
    pub fn load(path: &Path, units: MLComputeUnits) -> Result<Self> {
        let path = path
            .canonicalize()
            .with_context(|| format!("locate {}", path.display()))?;
        let url = NSURL::from_file_path(path).context("invalid model URL")?;
        // The configuration and URL stay live through the synchronous call.
        unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(units);
            MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
                .map(Self)
                .map_err(native_error)
        }
    }

    pub fn predict(&self, tokens: &[i32], mask: &[i32], size: usize) -> Result<Vec<f32>> {
        autoreleasepool(|_| {
            let input = input(tokens, mask)?;
            // Both the model and the provider stay live through the synchronous call.
            let output = unsafe {
                self.0
                    .predictionFromFeatures_error(ProtocolObject::from_ref(&*input))
            }
            .map_err(native_error)?;
            // The result is retained while its shape and elements are read.
            let values = unsafe {
                output
                    .featureValueForName(ns_string!("output"))
                    .and_then(|value| value.multiArrayValue())
            }
            .context("Core ML returned no output array")?;
            let count = unsafe { values.count() };
            ensure!(
                usize::try_from(count) == Ok(size),
                "expected {size} Core ML values, got {count}"
            );
            let values: Vec<_> = (0..count)
                .map(|index| {
                    // The index is bounded by the array's element count.
                    unsafe { values.objectAtIndexedSubscript(index) }.as_f32()
                })
                .collect();
            ensure!(
                values.iter().all(|value| value.is_finite()),
                "nonfinite Core ML output"
            );
            Ok(values)
        })
    }
}

fn input(tokens: &[i32], mask: &[i32]) -> Result<Retained<MLDictionaryFeatureProvider>> {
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
