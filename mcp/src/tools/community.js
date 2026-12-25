import { refreshCommunityDaily, searchCommunityPrs } from "../lib/community.js";

export async function handleSearchCommunityPrs(args) {
  return searchCommunityPrs({
    model: args.model,
    feature: args.feature,
    category: args.category,
    days: args.days,
    limit: args.limit,
  });
}

export async function handleRefreshCommunityDaily() {
  return refreshCommunityDaily();
}
