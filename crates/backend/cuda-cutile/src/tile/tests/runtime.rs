use cuda_core::sys::{
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_CLOCK_RATE as CLOCK,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH as BUS,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE as L2,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE as MEMORY_CLOCK,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT as SMS,
    CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_WARP_SIZE as WARP,
};
use infer_cuda_kernels::aot::runtime::Attribute;

/// The attribute numbers this runtime spells out match the driver header's.
#[test]
fn attribute_numbers_match_the_driver_header() {
    let header = |value: u32| i32::try_from(value).ok();
    for (attribute, value) in [
        (Attribute::ComputeMajor, MAJOR),
        (Attribute::ComputeMinor, MINOR),
        (Attribute::Multiprocessors, SMS),
        (Attribute::WarpSize, WARP),
        (Attribute::ClockKhz, CLOCK),
        (Attribute::MemoryClockKhz, MEMORY_CLOCK),
        (Attribute::MemoryBusWidthBits, BUS),
        (Attribute::L2CacheBytes, L2),
    ] {
        assert_eq!(Some(attribute.driver()), header(value), "{attribute:?}");
    }
}
