#include <gtest/gtest.h>
#include <glim_ros/cbs_native_imu_mean_bridge.hpp>
#include <glim/util/config.hpp>

namespace {
glim::IMUIntegrationParams params() {
  const std::string source_file = __FILE__;
  glim::GlobalConfig::instance(source_file.substr(0, source_file.find_last_of('/')) +
                              "/data/cbs_native_imu");
  return glim::IMUIntegrationParams();
}
gtsam::NavState seed() {
  return gtsam::NavState(gtsam::Pose3(), gtsam::Vector3(1, 0, 0));
}
void fill(glim::CbsNativeImuMeanBridge& h) {
  for (int i = 0; i <= 10; ++i)
    h.append(i*.01, gtsam::Vector3(2, 0, 9.81), gtsam::Vector3::Zero());
}
}

TEST(CbsNativeGlimMeanBridge, NativeRightFractionalIntervalsAndReverse) {
  glim::CbsNativeImuMeanBridge h(params()); fill(h);
  auto z = h.between(0, seed(), {}, .023, .071, .1);
  EXPECT_NEAR(z.x(), .071+.071*.071-.023-.023*.023, 1e-13);
  EXPECT_NEAR(z.z(), 0., 1e-13);
  auto inv = h.between(0, seed(), {}, .071, .023, .1);
  EXPECT_LT(gtsam::Pose3::Logmap(z.compose(inv)).norm(), 1e-13);
}

TEST(CbsNativeGlimMeanBridge, NativePredictionVariableMotionAndComposition) {
  const auto p = params();
  glim::CbsNativeImuMeanBridge h(p);
  glim::IMUIntegration native(p);
  for (int i = 0; i <= 10; ++i) {
    gtsam::Vector3 a(.2+i*.01, -.1, 9.81), w(.1,.2,.3-i*.01);
    h.append(.01*i, a, w); native.insert_imu(.01*i,a,w);
  }
  gtsam::imuBias::ConstantBias bias(gtsam::Vector3(.01,0.,.02),gtsam::Vector3(0.,.01,0.));
  int count;
  native.integrate_imu(0.,.071,bias,&count);
  const auto expected = native.integrated_measurements().predict(seed(),bias).pose();
  const auto actual = h.between(0,seed(),bias,0,.071,.1);
  EXPECT_LT(gtsam::Pose3::Logmap(expected.between(actual)).norm(),1e-14);
  auto u = [&](double a,double b){return h.between(0,seed(),bias,a,b,.1);};
  for (double offset : {-.009,0.,.007}) {
    auto z = u(.02,.02+offset).compose(u(.02+offset,.07+offset)).compose(u(.07+offset,.07));
    EXPECT_LT(gtsam::Pose3::Logmap(u(.02,.07).between(z)).norm(),1e-13);
  }
}

TEST(CbsNativeGlimMeanBridge, CausalityHistoryAndTransactionalFailure) {
  glim::CbsNativeImuMeanBridge h(params()); fill(h);
  auto u = [&](){return h.between(0,seed(),{},.023,.071,.1);};
  const auto before = u();
  EXPECT_THROW(h.append(.05,gtsam::Vector3::Zero(),gtsam::Vector3::Zero()),std::runtime_error);
  EXPECT_THROW(h.between(0,seed(),{},.023,.071,.05),std::runtime_error);
  EXPECT_THROW(h.between(0,seed(),{},.023,.11,.2),std::runtime_error);
  EXPECT_TRUE(before.equals(u(),0.));
  h.pruneBefore(.05);
  EXPECT_THROW(u(),std::runtime_error);
}

TEST(CbsNativeGlimMeanBridge, CurrentScanAlreadyAvailableBeforeFinishCallback) {
  glim::CbsNativeImuMeanBridge h(params()); fill(h);
  // Previous optimized scan at .05, current scan being processed at .08.
  // The sender's .071 endpoint is NOT future data at this current update.
  EXPECT_THROW(h.between(0,seed(),{},.05,.071,.05),std::runtime_error);
  EXPECT_NO_THROW(h.between(0,seed(),{},.05,.071,.08));
  EXPECT_THROW(h.between(0,seed(),{},.05,.09,.08),std::runtime_error);
}

TEST(CbsNativeGlimMeanBridge, AvailabilityIsReceivedImuNotScanPoseTimestamp) {
  glim::CbsNativeImuMeanBridge h(params());
  EXPECT_THROW(h.availableUntil(),std::runtime_error);
  fill(h);
  EXPECT_DOUBLE_EQ(h.availableUntil(),.1);
  // Camera endpoint later than newest .05 scan-start pose, but IMU already in
  // hand. This is prediction from an existing prior, not future-state access.
  EXPECT_NO_THROW(h.between(0,seed(),{},.05,.071,h.availableUntil()));
  EXPECT_THROW(h.between(0,seed(),{},.05,.101,h.availableUntil()),std::runtime_error);
}
