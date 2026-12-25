;(() => {
  let started = false;
  window.addEventListener("message", event => {
    if (started || event.source !== window.parent || event.data?.type !== "pae-workbench-context" || !event.ports[0]) return;
    started = true;
    const port = event.ports[0];
    let previous = "";
    function report() {
      const state = window.paePageContext?.();
      if (!state) return;
      const digest = JSON.stringify(state);
      if (digest === previous) return;
      previous = digest;
      port.postMessage({ kind: "snapshot", state });
    }
    const handled = new Set();
    port.onmessage = ({ data }) => {
      if (!data || data.kind !== "apply" || handled.has(data.id)) return;
      handled.add(data.id);
      let ok = true, error;
      try {
        if (typeof window.paeApplyParams !== "function") throw new Error("该页面不支持应用参数");
        window.paeApplyParams(data.params || {});
      } catch (e) { ok = false; error = String((e && e.message) || e || "应用参数失败").slice(0, 200); }
      report();
      port.postMessage({ kind: "applied", id: data.id, ok, error });
    };
    document.addEventListener("pointerdown", () => port.postMessage({ kind: "activate" }), { capture: true });
    report();
    setInterval(report, 150);
  });
})();
