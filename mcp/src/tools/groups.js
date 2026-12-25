import { listGroups } from "../groups.js";

export async function handleListDataGroups() {
  const listed = await listGroups();
  return {
    ok: true,
    configured: listed.configured,
    ...(listed.configured ? { root_id: listed.root_id || null, root_name: listed.root_name || "" } : {}),
    groups: listed.groups,
    message: listed.configured
      ? (listed.groups.length ? "可用数据组见 groups" : "数据根已配置，但还没有含 pae-group.json 清单的数据组")
      : "未配置本地数据根（PAE_MCP_DATA_ROOT）；请启动服务器时设置该环境变量",
  };
}
