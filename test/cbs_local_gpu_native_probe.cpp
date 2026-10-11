// Old public APIs only: run the same binary with installed vs candidate CUDA DSO.
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu.hpp>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <iomanip>
#include <iostream>

int main() {
  using namespace gtsam;
  std::cout << std::setprecision(17);
  std::vector<Eigen::Vector4d> pts;
  std::vector<Eigen::Matrix4d> covs;
  for(int x=0;x<12;++x) for(int y=0;y<12;++y) for(int z=0;z<6;++z) {
    pts.emplace_back(.31*x+.001*y*y,.32*y,.33*z+.002*x*x,1.);
    Eigen::Matrix4d cov=Eigen::Matrix4d::Identity()*.02; cov(3,3)=0; covs.push_back(cov);
  }
  gtsam_points::PointCloudCPU cpu; cpu.add_points(pts); cpu.add_covs(covs);
  auto cloud=gtsam_points::PointCloudGPU::clone(cpu);
  auto map=std::make_shared<gtsam_points::GaussianVoxelMapGPU>(.5); map->insert(*cloud);
  gtsam_points::StreamTempBufferRoundRobin streams(4);
  Values v; NonlinearFactorGraph g;
  for(size_t i=0;i<5;++i) v.insert(i,Pose3(Rot3(),Point3(.01*i,.004*i,0)));
  auto noise=noiseModel::Isotropic::Sigma(6,.1);
  g.emplace_shared<PriorFactor<Pose3>>(0,Pose3(),noise);
  for(size_t i=1;i<5;++i) g.emplace_shared<BetweenFactor<Pose3>>(i-1,i,v.at<Pose3>(i-1).between(v.at<Pose3>(i)),noise);
  for(size_t i=0;i<12;++i) {
    auto [stream,buffer]=streams.get_stream_buffer();
    g.emplace_shared<gtsam_points::IntegratedVGICPFactorGPU>(i%4,i%4+1,map,cloud,stream,buffer);
  }
  gtsam_points::NonlinearFactorSetGPU hook; hook.clear_counts(); hook.add(g);
  for(int step=0;step<12;++step) {
    for(size_t i=0;i<5;++i) {
      Vector6 d; d << .002*i,.001*i+.003*step,-.003*i,.01*i+.004*step,.004*i,-.002*i;
      v.update(i,Pose3::Expmap(d));
    }
    hook.linearize(v);
    auto linear=g.linearize(v);
    Marginals m(*linear,v);
    std::cout << "STEP " << step << "\n" << linear->augmentedHessian() << "\n"
              << m.jointMarginalCovariance(v.keys()).fullMatrix() << "\n";
    std::cout << "CACHED_ERROR " << g.error(v) << "\n";
    hook.error(v);
    std::cout << "HOOK_ERROR " << g.error(v) << "\n";
    std::cout << "SYNC " << g.linearize(v)->augmentedHessian() << "\n";
  }
}
