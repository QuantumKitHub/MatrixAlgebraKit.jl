@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"
if !is_buildkite
    TestSuite.test_chainrules_power()
end
