function createWorkbenchContext(send) {
  const tabId = Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, "0")).join("");
  let sequence = 0;
  let connected = false;
  let suspended = false;
  let port;
  let current = { page: "workbench", group: null, page_state: { ready: false } };
  let previous = "";
  let applied = null;

  function publish({ activate = false, heartbeat = false, closed = false } = {}) {
    if (!connected || (suspended && !closed)) return;
    const visible = !document.hidden;
    const receipt = applied;
    applied = null;
    const snapshot = { ...current, visible, applied: receipt || undefined };
    const digest = JSON.stringify(snapshot);
    if (!activate && !heartbeat && !closed && !receipt && digest === previous) return;
    previous = digest;
    send(closed ? { tab_id: tabId, sequence: ++sequence, closed: true }
      : { ...snapshot, tab_id: tabId, sequence: ++sequence, activate: visible && activate }, closed);
  }

  function open(page, group) {
    port?.close();
    port = null;
    current = { page, group: group ?? null, page_state: { ready: false } };
    publish({ activate: true });
  }

  function home(state) {
    const selected = state?.groups.find(group => group.group === state.active);
    if (current.page !== "workbench") open("workbench", selected?.group);
    connected = Boolean(state);
    current = {
      page: "workbench", group: selected?.group ?? null,
      page_state: { ready: Boolean(state), name: selected?.name, mounts: selected?.mounts },
    };
    publish({ activate: !previous && document.hasFocus() });
  }

  function attach(frame, page, group) {
    open(page, group);
    const channel = new MessageChannel();
    port = channel.port1;
    port.onmessage = ({ data }) => {
      if (port !== channel.port1 || !frame.isConnected) return;
      if (data?.kind === "activate") {
        publish({ activate: true });
      } else if (data?.kind === "snapshot") {
        current.page_state = data.state;
        publish();
      } else if (data?.kind === "applied") {
        applied = { id: String(data.id), ok: data.ok !== false, error: data.error ? String(data.error).slice(0, 200) : undefined };
        publish({ heartbeat: true });
      }
    };
    frame.addEventListener("load", () => {
      if (port === channel.port1 && frame.isConnected) {
        frame.contentWindow.postMessage({ type: "pae-workbench-context" }, "*", [channel.port2]);
      }
    }, { once: true });
  }

  window.addEventListener("focus", () => publish({ activate: true }));
  document.addEventListener("visibilitychange", () => publish({ activate: !document.hidden, heartbeat: true }));
  window.addEventListener("pagehide", () => {
    suspended = true;
    publish({ closed: true });
  });
  window.addEventListener("pageshow", () => {
    suspended = false;
    publish({ activate: true });
  });
  setInterval(() => publish({ heartbeat: true }), 3000);
  function deliver(apply) {
    if (!port || !apply || current.page !== apply.page) return;
    port.postMessage({ kind: "apply", id: apply.id, params: apply.params });
  }

  return { open, home, attach, deliver };
}
