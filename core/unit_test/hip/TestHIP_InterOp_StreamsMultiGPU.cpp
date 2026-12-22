// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <impl/Kokkos_DeviceManagement.hpp>
#include <TestHIP_Category.hpp>
#include <TestMultiGPU.hpp>

namespace {

struct TEST_CATEGORY_FIXTURE(multi_gpu) : public ::testing::Test {
  std::array<TEST_EXECSPACE, 2> execs;

  void SetUp() override {
    auto all =
        Kokkos::Experimental::create_instance_per_device<TEST_EXECSPACE>();
    if (all.size() < 2)
      GTEST_SKIP() << "Skipping HIP multi-gpu testing since current machine "
                      "only contains a single GPU.\n";
    execs = {all.front(), all.back()};
  }
};

TEST_F(TEST_CATEGORY_FIXTURE(multi_gpu), managed_views) {
  Kokkos::View<int *, TEST_EXECSPACE> view0(Kokkos::view_alloc("v0", execs[0]),
                                            100);
  Kokkos::View<int *, TEST_EXECSPACE> view(Kokkos::view_alloc("v", execs[1]),
                                           100);

  test_policies(execs[0], view0, execs[1], view);
}

TEST_F(TEST_CATEGORY_FIXTURE(multi_gpu), unmanaged_views) {
  KOKKOS_IMPL_HIP_SAFE_CALL(hipSetDevice(execs[0].hip_device()));
  int *p0;
  KOKKOS_IMPL_HIP_SAFE_CALL(
      hipMalloc(reinterpret_cast<void **>(&p0), sizeof(int) * 100));
  Kokkos::View<int *, TEST_EXECSPACE> view0(p0, 100);

  KOKKOS_IMPL_HIP_SAFE_CALL(hipSetDevice(execs[1].hip_device()));
  int *p;
  KOKKOS_IMPL_HIP_SAFE_CALL(
      hipMalloc(reinterpret_cast<void **>(&p), sizeof(int) * 100));
  Kokkos::View<int *, TEST_EXECSPACE> view(p, 100);

  test_policies(execs[0], view0, execs[1], view);
  KOKKOS_IMPL_HIP_SAFE_CALL(hipFree(p0));
  KOKKOS_IMPL_HIP_SAFE_CALL(hipFree(p));
}

TEST_F(TEST_CATEGORY_FIXTURE(multi_gpu), scratch_space) {
  test_scratch(execs[0], execs[1]);
}

TEST_F(TEST_CATEGORY_FIXTURE(multi_gpu), stream_sync_semantics_raw_hip) {
  // Test that stream synchronization behavior for various GPU APIs matches the
  // assumptions made in Kokkos for multi gpu support, namely, that any stream
  // (no matter which device it is created on) can be synced from any device.

  std::array<hipStream_t, 2> streams{execs[0].hip_stream(),
                                     execs[1].hip_stream()};
  std::array<int, 2> devices{execs[0].hip_device(), execs[1].hip_device()};

  // Allocate data.
  int *value;
  int *check;
  KOKKOS_IMPL_HIP_SAFE_CALL(
      hipHostMalloc(reinterpret_cast<void **>(&value), 1 * sizeof(int)));
  KOKKOS_IMPL_HIP_SAFE_CALL(
      hipHostMalloc(reinterpret_cast<void **>(&check), 1 * sizeof(int)));

  // Launch "long" kernel on device 0.
  KOKKOS_IMPL_HIP_SAFE_CALL(hipSetDevice(devices[0]));
  constexpr int size = 10000;
  accumulate_kernel<size><<<1, 1, 0, streams[0]>>>(value);

  // Wait for the kernel running on device 0 while we are on device 1, then
  // check the value.
  KOKKOS_IMPL_HIP_SAFE_CALL(hipSetDevice(devices[1]));
  KOKKOS_IMPL_HIP_SAFE_CALL(hipStreamSynchronize(streams[0]));
  copy_kernel<<<1, 1, 0, streams[1]>>>(check, value);
  KOKKOS_IMPL_HIP_SAFE_CALL(hipStreamSynchronize(streams[1]));
  ASSERT_EQ(check[0], size);

  // Cleanup.
  KOKKOS_IMPL_HIP_SAFE_CALL(hipHostFree(value));
  KOKKOS_IMPL_HIP_SAFE_CALL(hipHostFree(check));
}

TEST(TEST_CATEGORY, create_instance_per_device) {
  int before;
  KOKKOS_IMPL_HIP_SAFE_CALL(hipGetDevice(&before));
  auto execs = Kokkos::Experimental::create_instance_per_device<Kokkos::HIP>();
  int after;
  KOKKOS_IMPL_HIP_SAFE_CALL(hipGetDevice(&after));
  ASSERT_EQ(before, after);  // current device restored
  auto const &visible = Kokkos::Impl::get_visible_devices();
  ASSERT_EQ(static_cast<int>(execs.size()), Kokkos::num_devices());
  for (std::size_t i = 0; i < execs.size(); i++) {
    // Check that device order matches KOKKOS_VISIBLE_DEVICES
    ASSERT_EQ(execs[i].hip_device(), visible[i]);
    // Check that streams are new
    ASSERT_NE(execs[i].hip_stream(), Kokkos::HIP{}.hip_stream());
  }
}

}  // namespace
