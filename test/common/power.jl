using CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

if @isdefined(fast_tests) && fast_tests
    BLASFloats = (Float64, ComplexF64)
else
    BLASFloats = (Float32, Float64, ComplexF32, ComplexF64)
end

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"
if !is_buildkite
    for T in BLASFloats
        TestSuite.seed_rng!(123)
        TestSuite.test_power(T)
    end
    TestSuite.test_power_edge_cases()
    TestSuite.test_power_mixed_support(Array)
end
CUDA.functional() && TestSuite.test_power_mixed_support(CuArray)
AMDGPU.functional() && TestSuite.test_power_mixed_support(ROCArray)
