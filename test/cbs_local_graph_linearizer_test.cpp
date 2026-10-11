#include <glim_ros/cbs_local_graph_linearizer.hpp>
#include <cbs/bpsam/bpsam.h>
#include <cbs/bpsam/incremental_fixed_lag_bpsam_smoother.h>
#include <cbs/utils/relative_pose_covariance.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtest/gtest.h>
#include <gtsam_points/config.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/cuda/nonlinear_factor_set_gpu_create.hpp>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <iostream>
#include <mutex>

namespace {
using namespace gtsam;
using gtsam::symbol_shorthand::X;
using cbs::BPSAM;

SharedNoiseModel denseNoise() {
  Matrix6 a = Matrix6::Identity();
  a(0, 3) = 0.3; a(1, 4) = -0.2; a(2, 5) = 0.1;
  return noiseModel::Gaussian::Covariance(0.01 * a * a.transpose());
}

Values poses(size_t n, double shift = 0.0) {
  Values v;
  for (size_t i = 0; i < n; ++i) {
    Vector6 d;
    d << 0.002 * i, 0.001 * i + shift, -0.003 * i,
         0.01 * i + shift, 0.004 * i, -0.002 * i;
    v.insert(X(i), Pose3::Expmap(d));
  }
  return v;
}

NonlinearFactorGraph cpuGraph(const Values& v) {
  NonlinearFactorGraph g;
  g.emplace_shared<PriorFactor<Pose3>>(X(0), v.at<Pose3>(X(0)), denseNoise());
  g.push_back(NonlinearFactor::shared_ptr());
  for (size_t i = 1; i < v.size(); ++i)
    g.emplace_shared<BetweenFactor<Pose3>>(
        X(i - 1), X(i), v.at<Pose3>(X(i - 1)).between(v.at<Pose3>(X(i))), denseNoise());
  return g;
}

void nearMatrix(const Matrix& a, const Matrix& b, double abs, double rel) {
  ASSERT_EQ(a.rows(), b.rows()); ASSERT_EQ(a.cols(), b.cols());
  ASSERT_TRUE(a.allFinite()); ASSERT_TRUE(b.allFinite());
  EXPECT_LE((a - b).cwiseAbs().maxCoeff(), abs + rel * a.cwiseAbs().maxCoeff());
  std::cout << "E1_ERROR rows=" << a.rows() << " cols=" << a.cols()
            << " max_abs=" << (a-b).cwiseAbs().maxCoeff()
            << " bound=" << abs + rel*a.cwiseAbs().maxCoeff() << std::endl;
}

Matrix relativeCov(Marginals& m, const Values& v) {
  const auto a = v.at<Pose3>(X(0)), b = v.at<Pose3>(X(1));
  return cbs::relative_pose_covariance::compute(
      m.jointMarginalInformation({X(0), X(1)}), X(0), X(1), a, b, a.between(b),
      cbs::relative_pose_covariance::Mode::SchurRelativeBetween).covariance;
}

void compare(const NonlinearFactorGraph& g, const Values& v, bool gpu,
             bool candidate_first = false) {
  GaussianFactorGraph::shared_ptr a, b;
  if (candidate_first) {
    b = glim::linearizeCbsLocalGraphBatched(g, v); a = g.linearize(v);
  } else {
    a = g.linearize(v); b = glim::linearizeCbsLocalGraphBatched(g, v);
  }
  ASSERT_EQ(a->size(), g.size()); ASSERT_EQ(b->size(), g.size());
  for (size_t i = 0; i < g.size(); ++i) {
    ASSERT_EQ(bool((*a)[i]), bool((*b)[i]));
    if ((*a)[i]) EXPECT_EQ((*a)[i]->keys(), (*b)[i]->keys());
  }
  nearMatrix(a->augmentedHessian(), b->augmentedHessian(), gpu ? 1e-8 : 1e-12,
             gpu ? 1e-6 : 1e-12);
  Marginals ma(*a, v), mb(*b, v);
  const double atol = gpu ? 1e-10 : 1e-12, rtol = gpu ? 1e-6 : 1e-12;
  nearMatrix(ma.jointMarginalCovariance(v.keys()).fullMatrix(),
             mb.jointMarginalCovariance(v.keys()).fullMatrix(), atol, rtol);
  nearMatrix(relativeCov(ma, v), relativeCov(mb, v), atol, rtol);
}

TEST(LocalLinearizerCpu, DenseCovarianceHolesAndValues) {
  const Values v = poses(4); auto g = cpuGraph(v);
  compare(g, v, false); compare(g, poses(4, 0.02), false, true);
  compare(g, v, false);
}

struct TestBpsam : BPSAM {
  static Params params() { Params p; p.robot_id = 'g'; return p; }
  TestBpsam() : BPSAM(params()) {}
  void track(size_t slot) {
    CbsOdomKey k;
    k.source_agent = 'k'; k.from_pose_key = X(0); k.to_pose_key = X(1);
    active_cbs_odom_slots_[k] = {slot, getFactorsUnsafe()[slot]};
  }
};

TEST(LocalLinearizerCpu, LocalFilteringAndExactSidecarValues) {
  const auto v = poses(4); auto g = cpuGraph(v);
  g.emplace_shared<BetweenFactor<Pose3>>(X(0), X(1), Pose3(), denseNoise());
  TestBpsam s; s.update(g, v);
  // ISAM2 compacts inserted nulls. Track by the retained pointer, not input index.
  const auto& stored = s.getFactorsUnsafe();
  size_t slot = 0;
  for (; slot < stored.size(); ++slot) if (stored[slot] == g.back()) break;
  ASSERT_LT(slot, stored.size()); s.track(slot);
  const Values before = s.calculateEstimate();
  const KeySet active{X(0), X(1), X(2)};
  s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL, active);
  const Matrix ref = s.marginalCovariance(X(1));
  const auto count = s.marginalizationGraphFactorCount();
  bool called = false;
  s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL, active,
      [&](const NonlinearFactorGraph& local, const Values& values) {
        called = true;
        EXPECT_EQ(local.size(), stored.size()); EXPECT_FALSE(local[slot]);
        EXPECT_FALSE(values.exists(X(3)));
        for (Key key : values.keys())
          EXPECT_TRUE(values.at<Pose3>(key).equals(before.at<Pose3>(key), 0));
        for (const auto& f : local) if (f)
          for (Key key : f->keys()) EXPECT_TRUE(active.count(key));
        return glim::linearizeCbsLocalGraphBatched(local, values);
      });
  EXPECT_TRUE(called); EXPECT_EQ(s.marginalizationGraphFactorCount(), count);
  nearMatrix(ref, s.marginalCovariance(X(1)), 1e-12, 1e-12);
  EXPECT_TRUE(before.equals(s.calculateEstimate(), 0));
}

TEST(LocalLinearizerCpu, FailedCallbackRetainsPublishedCovarianceAndCount) {
  const auto v = poses(3); TestBpsam s; s.update(cpuGraph(v), v);
  s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL);
  const auto before = s.calculateEstimate(); const Matrix cov = s.marginalCovariance(X(1));
  const auto count = s.marginalizationGraphFactorCount();
  BPSAM::MarginalizationLinearizer fail = [](const auto&, const auto&)
      -> GaussianFactorGraph::shared_ptr { throw std::runtime_error("injected failure"); };
  EXPECT_THROW(s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL, fail), std::runtime_error);
  BPSAM::MarginalizationLinearizer bad = [](const auto&, const auto&) {
    return std::make_shared<GaussianFactorGraph>();
  };
  EXPECT_THROW(s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL, bad), std::invalid_argument);
  EXPECT_EQ(s.marginalizationGraphFactorCount(), count);
  nearMatrix(cov, s.marginalCovariance(X(1)), 0, 0);
  EXPECT_TRUE(before.equals(s.calculateEstimate(), 0));
  EXPECT_NO_THROW(s.setMarginalizationGraph(BPSAM::MarginalizationType::FULL, fail));
}

TEST(LocalLinearizerCpu, DuplicateReferencesAndReplacement) {
  const auto v = poses(3); auto g = cpuGraph(v); g.push_back(g.back());
  compare(g, v, false);
  g.back().reset(); compare(g, v, false, true);
  g.back() = std::make_shared<BetweenFactor<Pose3>>(X(0), X(2), Pose3(), denseNoise());
  compare(g, v, false);
}

TEST(LocalLinearizerCpu, FixedLagActiveKeysAfterMarginalization) {
  cbs::IncrementalFixedLagBpsamSmoother s(1.5, TestBpsam::params());
  const auto all = poses(5);
  for (size_t i=0;i<5;++i) {
    NonlinearFactorGraph g; Values v; v.insert(X(i),all.at<Pose3>(X(i)));
    if(i==0) g.emplace_shared<PriorFactor<Pose3>>(X(0),all.at<Pose3>(X(0)),denseNoise());
    else g.emplace_shared<BetweenFactor<Pose3>>(X(i-1),X(i),
        all.at<Pose3>(X(i-1)).between(all.at<Pose3>(X(i))),denseNoise());
    s.update(g,v,{{X(i),double(i)}});
    s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL);
    const Matrix ref=s.marginalCovariance(X(i));
    const Values before=s.calculateEstimate();
    s.setMarginalizationGraph(BPSAM::MarginalizationType::LOCAL,
        [&](const NonlinearFactorGraph& g,const Values& values){
          if(i>=2) EXPECT_FALSE(values.exists(X(i-2)));
          return glim::linearizeCbsLocalGraphBatched(g,values);
        });
    nearMatrix(ref,s.marginalCovariance(X(i)),1e-12,1e-12);
    EXPECT_TRUE(before.equals(s.calculateEstimate(),0));
  }
}

#ifdef GTSAM_POINTS_USE_CUDA
struct LocalLinearizerGpu : testing::Test {
  void SetUp() override {
    static std::once_flag once;
    std::call_once(once, [] {
      gtsam_points::LinearizationHook::register_hook([] {
        return gtsam_points::create_nonlinear_factor_set_gpu();
      });
    });
    std::vector<Eigen::Vector4d> pts;
    std::vector<Eigen::Matrix4d> covs;
    for (int x = 0; x < 12; ++x) for (int y = 0; y < 12; ++y) for (int z = 0; z < 6; ++z) {
      pts.emplace_back(0.31*x + 0.001*y*y, 0.32*y, 0.33*z + 0.002*x*x, 1.0);
      Eigen::Matrix4d cov = Eigen::Matrix4d::Identity()*0.02; cov(3,3)=0;
      covs.push_back(cov);
    }
    auto cpu = std::make_shared<gtsam_points::PointCloudCPU>();
    cpu->add_points(pts); cpu->add_covs(covs);
    cloud = gtsam_points::PointCloudGPU::clone(*cpu);
    map = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(0.5); map->insert(*cloud);
    streams.reset(new gtsam_points::StreamTempBufferRoundRobin(4));
  }
  NonlinearFactor::shared_ptr factor(Key a, Key b) {
    auto [stream, buffer] = streams->get_stream_buffer();
    return NonlinearFactor::shared_ptr(new gtsam_points::IntegratedVGICPFactorGPU(a,b,map,cloud,stream,buffer));
  }
  NonlinearFactorGraph graph(const Values& v, size_t n) {
    auto g = cpuGraph(v);
    for (size_t i = 0; i < n; ++i) g.push_back(factor(X(i % (v.size()-1)), X(i % (v.size()-1)+1)));
    return g;
  }
  gtsam_points::PointCloud::Ptr cloud;
  std::shared_ptr<gtsam_points::GaussianVoxelMapGPU> map;
  std::unique_ptr<gtsam_points::StreamTempBufferRoundRobin> streams;
};

TEST_F(LocalLinearizerGpu, MixedGraphBothOrdersFullCovarianceFreshValues) {
  const auto v = poses(5); auto g = graph(v, 12);
  compare(g, v, true); compare(g, poses(5,0.03), true, true); compare(g, v, true);
  auto* gpu = dynamic_cast<gtsam_points::IntegratedVGICPFactorGPU*>(g.back().get());
  ASSERT_NE(gpu,nullptr); EXPECT_GT(gpu->num_inliers(),100);
}

TEST_F(LocalLinearizerGpu, DuplicateRemovalReplacement) {
  const auto v = poses(4); auto g = graph(v, 8);
  g.push_back(g.back()); compare(g,v,true); g.resize(g.size()-1);
  g[g.size()-2].reset(); compare(g,v,true,true);
  g.back() = factor(X(0),X(3)); compare(g,poses(4,0.015),true);
}

class ThrowPrior : public PriorFactor<Pose3> {
 public:
  ThrowPrior() : PriorFactor<Pose3>(gtsam::symbol_shorthand::X(0), Pose3(), denseNoise()) {}
  GaussianFactor::shared_ptr linearize(const Values&) const override {
    throw std::runtime_error("CPU factor failure after GPU preparation");
  }
};
TEST_F(LocalLinearizerGpu, CpuFailureDrainsPreparedCaches) {
  const auto v = poses(4); auto g = graph(v, 8);
  auto prior = g[0]; g[0] = std::make_shared<ThrowPrior>();
  EXPECT_THROW(glim::linearizeCbsLocalGraphBatched(g,v),std::runtime_error);
  g[0]=prior;
  // Baseline goes FIRST at different Values: stale prepared GPU blocks would fail.
  compare(g,poses(4,0.025),true);
}

TEST_F(LocalLinearizerGpu, ErrorEvaluationAfterBatchUsesNewValues) {
  const auto a=poses(4), b=poses(4,0.05);
  auto old=graph(a,8), candidate=graph(a,8);
  old.linearize(a); glim::linearizeCbsLocalGraphBatched(candidate,a);
  const double expected=old.error(b), actual=candidate.error(b);
  EXPECT_NEAR(expected,actual,1e-8+1e-6*std::abs(expected));
}

TEST_F(LocalLinearizerGpu, IndependentHistoriesAndNativeCacheInterleaving) {
  const auto initial=poses(5);
  auto old=graph(initial,12), candidate=graph(initial,12);
  for(int step=0;step<40;++step) {
    const auto v=poses(5,.06*std::sin(.4*step));
    // Exercise existing native compaction, including an unconsumed error cache.
    if(step%5==0) {
      for(auto* g : {&old,&candidate}) {
        gtsam_points::NonlinearFactorSetGPU native; native.clear_counts(); native.add(*g);
        native.linearize(v); g->linearize(v);
      }
    }
    auto a=old.linearize(v), b=glim::linearizeCbsLocalGraphBatched(candidate,v);
    nearMatrix(a->augmentedHessian(),b->augmentedHessian(),1e-8,1e-6);
    Marginals ma(*a,v),mb(*b,v);
    nearMatrix(ma.jointMarginalCovariance(v.keys()).fullMatrix(),
               mb.jointMarginalCovariance(v.keys()).fullMatrix(),1e-10,1e-6);
    nearMatrix(relativeCov(ma,v),relativeCov(mb,v),1e-10,1e-6);
    const auto next=poses(5,.07*std::cos(.3*step));
    const auto expected=old.error(next), actual=candidate.error(next);
    EXPECT_DOUBLE_EQ(expected,actual);
  }
}

TEST_F(LocalLinearizerGpu, PendingNativeLinearizationFallsBackWithoutOverwrite) {
  const auto a=poses(4),b=poses(4,.05);
  auto old=graph(a,8),candidate=graph(a,8);
  for(auto* g : {&old,&candidate}) {
    gtsam_points::NonlinearFactorSetGPU native; native.clear_counts(); native.add(*g); native.linearize(a);
  }
  // Old behavior consumes its pending result, even at other Values. Do not
  // "repair" that pre-existing native policy from inside the covariance helper.
  nearMatrix(old.linearize(b)->augmentedHessian(),
             glim::linearizeCbsLocalGraphBatched(candidate,b)->augmentedHessian(),0,0);
  EXPECT_DOUBLE_EQ(old.error(b),candidate.error(b));
  compare(candidate,poses(4,.025),true);
}

TEST_F(LocalLinearizerGpu, UnaryGpuFactor) {
  const auto v=poses(4); auto g=graph(v,5);
  auto [stream,buffer]=streams->get_stream_buffer();
  g.emplace_shared<gtsam_points::IntegratedVGICPFactorGPU>(Pose3(),X(2),map,cloud,stream,buffer);
  compare(g,v,true); compare(g,poses(4,.04),true,true);
}

class DerivedGpu : public gtsam_points::IntegratedVGICPFactorGPU {
 public:
  using IntegratedVGICPFactorGPU::IntegratedVGICPFactorGPU;
  void issue_linearize(const void*,const void*,void*) override {
    throw std::runtime_error("derived factor must not enter compatibility batch");
  }
};
TEST_F(LocalLinearizerGpu, DerivedGpuUsesWholeGraphSynchronousFallback) {
  const auto v=poses(4); auto g=graph(v,5);
  auto [stream,buffer]=streams->get_stream_buffer();
  g.emplace_shared<DerivedGpu>(X(1),X(2),map,cloud,stream,buffer);
  compare(g,v,true); compare(g,poses(4,.03),true,true);
}

TEST_F(LocalLinearizerGpu, PreflightRejectsInvalidSetWithoutPreparedCaches) {
  const auto v=poses(4); auto g=graph(v,5);
  Values missing=v; missing.erase(X(2));
  EXPECT_THROW(glim::linearizeCbsLocalGraphBatched(g,missing),std::exception);
  auto clean=[&] {
    for(const auto& f:g) if(auto* gpu=dynamic_cast<gtsam_points::IntegratedVGICPFactorGPU*>(f.get()))
      EXPECT_FALSE(gpu->has_cached_linearization());
  };
  clean();
  gtsam_points::NonlinearFactorSetGPU batch; batch.clear_counts(); batch.add(g);
  EXPECT_THROW(batch.linearizePreservingSynchronousVGICP(missing),std::exception); clean();
  batch.add(g.back());
  EXPECT_THROW(batch.linearizePreservingSynchronousVGICP(v),std::invalid_argument); clean();
  compare(g,poses(4,.02),true);
  gtsam_points::NonlinearFactorSetGPU native; native.clear_counts(); native.add(g); native.linearize(v);
  gtsam_points::NonlinearFactorSetGPU pending; pending.clear_counts(); pending.add(g);
  EXPECT_THROW(pending.linearizePreservingSynchronousVGICP(v),std::invalid_argument);
  for(const auto& f:g) if(auto* gpu=dynamic_cast<gtsam_points::IntegratedVGICPFactorGPU*>(f.get()))
    EXPECT_TRUE(gpu->has_cached_linearization());
  g.linearize(v); clean();
}

TEST_F(LocalLinearizerGpu, DISABLED_Timing) {
  using Clock = std::chrono::steady_clock;
  for (size_t n : {8u,64u,256u}) {
    const auto v=poses(16); auto g=graph(v,n);
    std::vector<double> old_ms,new_ms;
    auto run = [&](bool batch) {
      auto begin=Clock::now();
      auto linear=batch ? glim::linearizeCbsLocalGraphBatched(g,v) : g.linearize(v);
      Marginals m(*linear,v); auto cov=m.marginalCovariance(X(1));
      EXPECT_TRUE(cov.allFinite());
      return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    };
    for(int i=0;i<3;++i){run(false);run(true);}
    for(int i=0;i<25;++i) {
      if(i%2){new_ms.push_back(run(true));old_ms.push_back(run(false));}
      else{old_ms.push_back(run(false));new_ms.push_back(run(true));}
    }
    auto output=[&](const char* label,std::vector<double> x) {
      std::sort(x.begin(),x.end());
      std::cout << "E1_TIMING gpu_factors=" << n << " points=864 poses=16 mode=" << label
                << " samples=25 median_ms=" << x[12] << " p95_ms=" << x[23]
                << " max_ms=" << x.back() << std::endl;
    };
    output("baseline",old_ms);output("batched",new_ms);
  }
}
#endif
} // namespace
