#include <gtest/gtest.h>
#include <glim_ros/cbs_diagnostic_budget.hpp>

#include <vector>

TEST(CbsDiagnosticBudget, DisabledByDefaultDoesNoExpensiveWork) {
  glim::CbsDiagnosticBudget budget;
  int evaluations = 0;
  for (int i = 0; i < 10000; ++i) {
    if (budget.shouldSample()) ++evaluations;
  }
  EXPECT_EQ(evaluations, 0);
  EXPECT_EQ(budget.samples(), 0u);
  EXPECT_EQ(budget.seen(), 10000u);
}

TEST(CbsDiagnosticBudget, ExplicitDisableOverridesPositiveBudget) {
  glim::CbsDiagnosticBudget budget;
  budget.configure(false, 1, 100);
  for (int i = 0; i < 1000; ++i) EXPECT_FALSE(budget.shouldSample());
}

TEST(CbsDiagnosticBudget, StrideAndCapAreBothEnforced) {
  glim::CbsDiagnosticBudget budget;
  budget.configure(true, 20, 3);
  std::vector<int> selected;
  for (int i = 0; i < 1000; ++i) {
    if (budget.shouldSample()) selected.push_back(i);
  }
  EXPECT_EQ(selected, (std::vector<int>{0, 20, 40}));
  EXPECT_EQ(budget.samples(), 3u);
}

TEST(CbsDiagnosticBudget, ZeroAndNegativeCapsNeverMeanUnlimited) {
  for (int cap : {0, -1}) {
    glim::CbsDiagnosticBudget budget;
    budget.configure(true, 1, cap);
    for (int i = 0; i < 1000; ++i) EXPECT_FALSE(budget.shouldSample());
  }
}

TEST(CbsDiagnosticBudget, InvalidStrideClampsToOne) {
  for (int stride : {0, -10}) {
    glim::CbsDiagnosticBudget budget;
    budget.configure(true, stride, 2);
    EXPECT_TRUE(budget.shouldSample());
    EXPECT_TRUE(budget.shouldSample());
    EXPECT_FALSE(budget.shouldSample());
  }
}

TEST(CbsDiagnosticBudget, ReconfigureStartsFreshBudget) {
  glim::CbsDiagnosticBudget budget;
  budget.configure(true, 1, 1);
  EXPECT_TRUE(budget.shouldSample());
  EXPECT_FALSE(budget.shouldSample());
  budget.configure(true, 5, 1);
  EXPECT_EQ(budget.seen(), 0u);
  EXPECT_EQ(budget.samples(), 0u);
  EXPECT_TRUE(budget.shouldSample());
  EXPECT_FALSE(budget.shouldSample());
}
