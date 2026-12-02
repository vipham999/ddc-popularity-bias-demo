from ddc_demo import DemoRecommender


baseline = DemoRecommender(
    dataset="yelp",
    backbone="lightgcn",
    variant="baseline",
    device="cpu",
)
ddc = DemoRecommender(
    dataset="yelp",
    backbone="lightgcn",
    variant="ddc",
    device="cpu",
)

user_index = 100
baseline_result = baseline.recommend(user_index=user_index, topk=10)
ddc_result = ddc.recommend(user_index=user_index, topk=10)

print(baseline_result)
print(ddc_result)

