// Copyright © 2024 Apple Inc.

// The CPU backend of mlx compiles fused operations with a C++ compiler that it
// starts at run time. An app in the App Sandbox may not start one, and iOS and a
// Mac without the command line tools have none. Thus every Apple platform takes
// the version that does not compile: `compile` fuses the operations of the GPU,
// and those of the CPU run one by one.
#include "../mlx/mlx/backend/no_cpu/compiled.cpp"
