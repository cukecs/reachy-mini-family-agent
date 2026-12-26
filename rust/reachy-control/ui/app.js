const invoke = window.__TAURI__.core.invoke;

const state = {
  settings: null,
  localModel: {},
  models: [],
  envKeys: {},
  devToken: "",
  selectedModelId: null,
  selectedProfileId: null,
  renderedTranscript: "",
};

const $ = (id) => document.getElementById(id);

function appendLog(msg) {
  const box = $("actionLogBox");
  const stamp = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  box.textContent += `[${stamp}] ${msg}\n`;
  box.scrollTop = box.scrollHeight;
  $("toastMsg").textContent = msg;
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "logs") refreshLogFile();
    if (btn.dataset.tab === "profiles") refreshProfiles();
  });
});

// Toolbar script actions
async function runActionScript(filename, label) {
  appendLog(`${label}...`);
  try {
    const res = await invoke("run_script", { filename });
    if (res.ok) {
      appendLog(res.output || `${label}完成`);
    } else {
      appendLog(`失败(${res.exit_code})：${res.output}`);
      alert(`${label}失败：\n${res.output}`);
    }
  } catch (err) {
    appendLog(`${label}出错：${err}`);
    alert(`${label}出错：${err}`);
  } finally {
    pollStatus();
  }
}

$("btnWake").onclick = () => runActionScript("start-autonomous-agent.ps1", "正在唤醒机器人");
$("btnShutdown").onclick = () => runActionScript("soft-shutdown-reachy.ps1", "正在让机器人软关机");
$("btnStartAi").onclick = () => runActionScript("start-stack-hidden.ps1", "正在启动 AI 服务");
$("btnStopAi").onclick = () => runActionScript("stop-ai-stack.ps1", "正在停止 AI 服务");
$("btnRestartAgent").onclick = () => runActionScript("restart-robot-agent.ps1", "正在重启对话 Agent");
$("btnStopSpeech").onclick = async () => {
  try {
    await invoke("interrupt_speech");
    appendLog("已发送停止语音输出指令");
  } catch (e) {
    alert(`停止说话失败：${e}`);
  }
};

// Remote ask / say
async function sendRemote(action) {
  const input = $("remotePrompt");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  appendLog(`远程 ${action}：${text}`);
  try {
    const res = await invoke("send_remote_command", { action, text });
    if (res.ok) {
      appendLog(`远程指令完成：${res.reply || res.message || "OK"}`);
    } else {
      appendLog(`远程指令返回：${JSON.stringify(res)}`);
    }
  } catch (e) {
    appendLog(`远程指令失败：${e}`);
  }
}
$("btnRemoteAsk").onclick = () => sendRemote("ask");
$("btnRemoteSay").onclick = () => sendRemote("say");
$("remotePrompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendRemote("ask");
});

// Live polling
async function pollLive() {
  try {
    const snap = await invoke("get_live_snapshot");
    const img = $("cameraImg");
    const ph = $("cameraPlaceholder");
    if (snap.camera_data_url) {
      img.src = snap.camera_data_url;
      img.classList.add("ready");
      ph.style.display = "none";
    }
    $("summaryBadge").textContent = snap.camera_live ? "摄像头实时共享中" : "等待机器人摄像头";
    $("liveDot").classList.toggle("online", !!snap.camera_live);

    if (snap.runtime_state && Array.isArray(snap.runtime_state.messages)) {
      const msgs = snap.runtime_state.messages;
      const serialized = JSON.stringify(msgs);
      if (serialized !== state.renderedTranscript) {
        state.renderedTranscript = serialized;
        const box = $("transcriptBox");
        box.innerHTML = "";
        for (const m of msgs) {
          const role = m.role || "assistant";
          const div = document.createElement("div");
          div.className = `msg ${role}`;
          const meta = document.createElement("div");
          meta.className = "msg-meta";
          const who = role === "user" ? "你" : "Reachy";
          meta.textContent = `${who}${m.route ? " · " + m.route : ""}  ${m.time || ""}`;
          const body = document.createElement("div");
          body.className = "msg-body";
          body.textContent = m.text || "";
          div.appendChild(meta);
          div.appendChild(body);
          box.appendChild(div);
        }
        box.scrollTop = box.scrollHeight;
      }
    }
  } catch (_) {}
}

async function pollStatus() {
  try {
    const st = await invoke("get_service_status");
    let rText = `机器人：${st.daemon_state}`;
    if (st.camera_live) rText += " · 对话运行中";
    $("robotStatus").textContent = rText;
    $("aiStatus").textContent = st.router_ok
      ? `AI：在线 (${st.active_model || "router"})`
      : "AI：离线";
  } catch (_) {}
}

// Profiles
async function refreshProfiles() {
  try {
    const list = await invoke("profiles_list");
    const tbody = $("profilesTbody");
    tbody.innerHTML = "";
    for (const p of list) {
      const tr = document.createElement("tr");
      tr.dataset.uid = p.user_id;
      if (p.user_id === state.selectedProfileId) tr.classList.add("selected");
      tr.innerHTML = `<td></td><td>${p.face_count ?? 0}</td><td>${p.voice_count ?? 0}</td><td>${p.fact_count ?? 0}</td>`;
      tr.children[0].textContent = p.display_name || p.user_id;
      tr.onclick = () => selectProfile(p.user_id);
      tbody.appendChild(tr);
    }
    if (state.selectedProfileId && list.some((p) => p.user_id === state.selectedProfileId)) {
      await loadProfileDetail(state.selectedProfileId);
    } else if (list.length) {
      await selectProfile(list[0].user_id);
    } else {
      state.selectedProfileId = null;
      $("profId").value = "";
      $("profName").value = "";
      $("profBioSummary").textContent = "暂无家庭成员记录";
      $("factsTbody").innerHTML = "";
    }
  } catch (e) {
    $("profStatus").textContent = `读取失败：${e}`;
  }
}

async function selectProfile(uid) {
  state.selectedProfileId = uid;
  document.querySelectorAll("#profilesTbody tr").forEach((tr) => {
    tr.classList.toggle("selected", tr.dataset.uid === uid);
  });
  await loadProfileDetail(uid);
}

async function loadProfileDetail(uid) {
  try {
    const data = await invoke("profile_show", { userId: uid });
    $("profId").value = uid;
    $("profName").value = data.name || uid;
    $("profBioSummary").textContent = `当前特征：人脸 ${data.face_templates ?? 0} 条 · 声纹 ${data.voice_templates ?? 0} 条`;
    const tbody = $("factsTbody");
    tbody.innerHTML = "";
    for (const f of data.facts || []) {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td></td><td></td><td></td>";
      tr.children[0].textContent = f.key || "";
      tr.children[1].textContent = f.value || "";
      tr.children[2].textContent = f.visibility || "private";
      tr.onclick = () => {
        $("factKey").value = f.key || "";
        $("factValue").value = f.value || "";
        $("factVis").value = f.visibility || "private";
      };
      tbody.appendChild(tr);
    }
  } catch (e) {
    $("profStatus").textContent = `加载详情失败：${e}`;
  }
}

$("btnRefreshProfiles").onclick = refreshProfiles;
$("btnCreateProfile").onclick = async () => {
  const name = prompt("请输入新成员姓名：");
  if (!name || !name.trim()) return;
  try {
    const res = await invoke("profile_create", { name: name.trim() });
    state.selectedProfileId = res.user_id;
    $("profStatus").textContent = `已创建成员：${res.name} (${res.user_id})`;
    appendLog(`资料库：创建成员 ${res.name}`);
    await refreshProfiles();
  } catch (e) {
    alert(`新增失败：${e}`);
  }
};
$("btnRenameProfile").onclick = async () => {
  if (!state.selectedProfileId) return alert("请先在左侧选择一名成员");
  const name = $("profName").value.trim();
  if (!name) return alert("姓名不能为空");
  try {
    await invoke("profile_rename", { userId: state.selectedProfileId, name });
    $("profStatus").textContent = `已改名为：${name}`;
    appendLog(`资料库：成员 ${state.selectedProfileId} 改名为 ${name}`);
    await refreshProfiles();
  } catch (e) {
    alert(`改名失败：${e}`);
  }
};
$("btnDeleteProfile").onclick = async () => {
  if (!state.selectedProfileId) return;
  const name = $("profName").value.trim() || state.selectedProfileId;
  if (!confirm(`确定删除成员“${name}”及其所有人脸/声纹/记忆吗？`)) return;
  try {
    await invoke("profile_delete", { userId: state.selectedProfileId });
    appendLog(`资料库：已删除成员 ${name}`);
    state.selectedProfileId = null;
    await refreshProfiles();
  } catch (e) {
    alert(`删除失败：${e}`);
  }
};
async function captureBio(modality) {
  if (!state.selectedProfileId) return alert("请先在左侧选择一名成员");
  const label = modality === "face" ? "人脸" : "声纹";
  const name = $("profName").value.trim() || state.selectedProfileId;
  const replace = $("profReplaceBio").checked;
  $("profStatus").textContent = `正在为“${name}”采集${label}特征，请配合提示操作...`;
  try {
    const res = await invoke("profile_capture_biometric", {
      userId: state.selectedProfileId,
      name,
      modality,
      replace,
    });
    $("profStatus").textContent = res.message || `${label}更新完成`;
    appendLog(`资料库：${res.message || label + "更新完成"}`);
    await refreshProfiles();
  } catch (e) {
    $("profStatus").textContent = `失败：${e}`;
    alert(`${label}采集失败：${e}`);
  }
}
$("btnCapFace").onclick = () => captureBio("face");
$("btnCapVoice").onclick = () => captureBio("voice");
async function clearBio(modality) {
  if (!state.selectedProfileId) return alert("请先在左侧选择一名成员");
  const label = modality === "face" ? "人脸" : "声纹";
  if (!confirm(`确定清空该成员的所有${label}特征吗？`)) return;
  try {
    await invoke("profile_clear_biometrics", { userId: state.selectedProfileId, modality });
    $("profStatus").textContent = `已清空${label}特征`;
    await refreshProfiles();
  } catch (e) {
    alert(`清空失败：${e}`);
  }
}
$("btnClearFace").onclick = () => clearBio("face");
$("btnClearVoice").onclick = () => clearBio("voice");
$("btnSaveFact").onclick = async () => {
  if (!state.selectedProfileId) return alert("请先选择成员");
  const key = $("factKey").value.trim();
  const value = $("factValue").value.trim();
  if (!key || !value) return alert("键名和内容不能为空");
  try {
    await invoke("profile_set_fact", {
      userId: state.selectedProfileId,
      key,
      value,
      visibility: $("factVis").value,
    });
    $("profStatus").textContent = `已保存记忆：${key}`;
    await refreshProfiles();
  } catch (e) {
    alert(`保存记忆失败：${e}`);
  }
};
$("btnDeleteFact").onclick = async () => {
  if (!state.selectedProfileId) return;
  const key = $("factKey").value.trim();
  if (!key) return;
  try {
    await invoke("profile_delete_fact", { userId: state.selectedProfileId, key });
    $("factKey").value = "";
    $("factValue").value = "";
    $("profStatus").textContent = `已删除记忆：${key}`;
    await refreshProfiles();
  } catch (e) {
    alert(`删除记忆失败：${e}`);
  }
};

// Settings & Model Catalog
function renderModelCatalog() {
  const tbody = $("modelsTbody");
  tbody.innerHTML = "";
  for (const m of state.models) {
    const tr = document.createElement("tr");
    tr.dataset.id = m.id;
    if (m.id === state.selectedModelId) tr.classList.add("selected");
    tr.innerHTML = "<td></td><td></td><td></td><td></td><td></td>";
    tr.children[0].textContent = m.name || m.id;
    tr.children[1].textContent = m.id;
    tr.children[2].textContent = m.model || "";
    tr.children[3].textContent = m.base_url || "";
    tr.children[4].textContent = m.api_key_env || "";
    tr.onclick = () => selectModel(m.id);
    tbody.appendChild(tr);
  }
  const ids = state.models.map((m) => m.id);
  for (const selId of ["selDefaultModel", "selCloudModel", "selVisionModel"]) {
    const sel = $(selId);
    const prev = sel.value;
    sel.innerHTML = "";
    for (const m of state.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} (${m.name || m.model})`;
      sel.appendChild(opt);
    }
    if (ids.includes(prev)) sel.value = prev;
  }
}

function selectModel(id) {
  state.selectedModelId = id;
  document.querySelectorAll("#modelsTbody tr").forEach((tr) => {
    tr.classList.toggle("selected", tr.dataset.id === id);
  });
  const m = state.models.find((x) => x.id === id);
  if (!m) return;
  $("mId").value = m.id || "";
  $("mName").value = m.name || "";
  $("mBaseUrl").value = m.base_url || "";
  $("mModel").value = m.model || "";
  $("mKeyEnv").value = m.api_key_env || "";
  $("mKeyVal").value = m.api_key_env ? (state.envKeys[m.api_key_env] || "") : "";
  $("mTimeout").value = String(m.timeout_seconds ?? 120);
  $("mMaxTokens").value = String(m.max_tokens ?? 2048);
  $("mTemp").value = String(m.temperature ?? 0.7);
  $("mExtra").value = JSON.stringify(m.extra_body || {});
}

function clearModelForm() {
  state.selectedModelId = null;
  ["mId", "mName", "mBaseUrl", "mModel", "mKeyEnv", "mKeyVal"].forEach((id) => ($(id).value = ""));
  $("mTimeout").value = "120";
  $("mMaxTokens").value = "2048";
  $("mTemp").value = "0.7";
  $("mExtra").value = "{}";
  document.querySelectorAll("#modelsTbody tr").forEach((tr) => tr.classList.remove("selected"));
}

function upsertModel(silent = false) {
  const id = $("mId").value.trim();
  if (!id) {
    if (silent) return false;
    throw new Error("请填写模型 ID");
  }
  if (!/^[A-Za-z0-9_-]+$/.test(id)) throw new Error("模型 ID 只能包含英文、数字、下划线和短横线");
  const baseUrl = $("mBaseUrl").value.trim().replace(/\/+$/, "");
  const modelName = $("mModel").value.trim();
  if (!baseUrl || !modelName) throw new Error("API 地址和接口模型名不能为空");
  const extra = JSON.parse($("mExtra").value.trim() || "{}");
  const item = {
    id,
    name: $("mName").value.trim() || id,
    base_url: baseUrl,
    model: modelName,
    api_key_env: $("mKeyEnv").value.trim(),
    timeout_seconds: Number($("mTimeout").value) || 120,
    max_tokens: parseInt($("mMaxTokens").value, 10) || 2048,
    temperature: Number($("mTemp").value),
    extra_body: extra,
  };
  if (Number.isNaN(item.temperature)) item.temperature = 0.7;
  const idx = state.models.findIndex((m) => m.id === id);
  if (idx >= 0) state.models[idx] = item;
  else state.models.push(item);
  if (item.api_key_env) {
    state.envKeys[item.api_key_env] = $("mKeyVal").value.trim();
  }
  state.selectedModelId = id;
  renderModelCatalog();
  if (!silent) appendLog(`模型列表已更新：${item.name} (${id})`);
  return true;
}

$("btnUpsertModel").onclick = () => {
  try { upsertModel(false); } catch (e) { alert(`模型配置无效：${e.message}`); }
};
$("btnClearModel").onclick = clearModelForm;
$("btnDeleteModel").onclick = () => {
  if (!state.selectedModelId) return alert("请先选择一个模型");
  if (state.models.length <= 1) return alert("至少保留一个模型");
  state.models = state.models.filter((m) => m.id !== state.selectedModelId);
  clearModelForm();
  renderModelCatalog();
};

async function loadSettings() {
  try {
    const res = await invoke("load_all_config");
    state.settings = res.settings || {};
    state.localModel = res.local_model || {};
    state.models = Array.isArray(state.settings.models) ? state.settings.models.map((m) => ({ ...m })) : [];
    state.envKeys = { ...(res.env_keys || {}) };
    state.devToken = res.dev_token || "";

    renderModelCatalog();
    const r = state.settings.router || {};
    if (r.default_model_id) $("selDefaultModel").value = r.default_model_id;
    if (r.cloud_model_id) $("selCloudModel").value = r.cloud_model_id;
    if (r.vision_model_id) $("selVisionModel").value = r.vision_model_id;

    $("cfgConf").value = r.confidence_threshold ?? 0.68;
    $("cfgClassifyTimeout").value = r.classify_timeout_seconds ?? 30;
    $("cfgLongChars").value = r.long_input_chars ?? 1600;

    const a = state.settings.agent || {};
    $("cfgHistBudget").value = a.history_token_budget ?? 49152;
    $("cfgCloudHistBudget").value = a.cloud_history_token_budget ?? 32768;
    $("cfgMaxMsgs").value = a.history_max_messages ?? 5000;

    const lm = state.localModel;
    $("rtServerPath").value = lm.server_path ?? "";
    $("rtModelPath").value = lm.model_path ?? "";
    $("rtMmprojPath").value = lm.mmproj_path ?? "";
    $("rtAlias").value = lm.alias ?? "qwen3.5-9b";
    $("rtHost").value = lm.host ?? "127.0.0.1";
    $("rtPort").value = lm.port ?? 11435;
    $("rtCtx").value = lm.context_size ?? 65536;
    $("rtGpuLayers").value = lm.gpu_layers ?? 99;
    $("rtCacheK").value = lm.cache_type_k ?? "q4_0";
    $("rtCacheV").value = lm.cache_type_v ?? "q4_0";
    $("rtParallel").value = lm.parallel ?? 1;
    $("rtReasonBudget").value = lm.reasoning_budget ?? 0;
    $("rtImgMin").value = lm.image_min_tokens ?? 1024;
    $("rtImgMax").value = lm.image_max_tokens ?? 1024;
    $("rtFlashAttn").value = String(lm.flash_attention ?? true);
    $("rtMmprojOffload").value = String(lm.mmproj_offload ?? true);

    const sf = state.settings.speech_filter || {};
    $("sfEnabled").value = String(sf.enabled ?? true);
    $("sfThreshold").value = sf.threshold ?? 0.58;
    $("sfMinSpeech").value = sf.min_speech_seconds ?? 0.2;
    $("sfMinContig").value = sf.min_contiguous_seconds ?? 0.128;
    $("sfMinRms").value = sf.min_rms ?? 0.004;

    const gate = state.settings.conversation_gate || {};
    $("gateMode").value = gate.mode || "family_voice_or_wake";
    $("gateWords").value = Array.isArray(gate.wake_words) ? gate.wake_words.join(", ") : "天线宝宝, Reachy";
    $("gateWindow").value = gate.active_window_seconds ?? 45;

    const net = state.settings.network_tools || {};
    $("netEnabled").value = String(net.enabled ?? true);
    $("netProvider").value = net.search?.provider ?? "ddgs";
    $("netSearx").value = net.search?.searxng_url ?? "";

    const sing = state.settings.singing || {};
    $("singEnabled").value = String(sing.enabled ?? true);
    $("singScoreRoot").value = sing.score_root ?? "D:\\ReachyAI\\data\\scores";
    $("singSpeaker").value = sing.speaker ?? "Gentle";

    const dev = state.settings.dev_interface || {};
    $("devEnabled").value = String(dev.enabled ?? true);
    $("devHost").value = dev.listen_host ?? "127.0.0.1";
    $("devPort").value = dev.listen_port ?? 8078;
    $("devAllowEdit").value = String(dev.allow_code_edit ?? false);

    appendLog("已载入模型和系统配置");
  } catch (e) {
    alert(`读取配置失败：${e}`);
  }
}

async function saveSettings(restart) {
  try {
    if ($("mId").value.trim()) upsertModel(true);
    const updated = JSON.parse(JSON.stringify(state.settings || {}));
    updated.models = state.models;
    updated.router = {
      ...(updated.router || {}),
      default_model_id: $("selDefaultModel").value,
      cloud_model_id: $("selCloudModel").value,
      vision_model_id: $("selVisionModel").value,
      confidence_threshold: Number($("cfgConf").value),
      classify_timeout_seconds: Number($("cfgClassifyTimeout").value),
      long_input_chars: parseInt($("cfgLongChars").value, 10),
    };
    updated.agent = {
      ...(updated.agent || {}),
      history_token_budget: parseInt($("cfgHistBudget").value, 10),
      cloud_history_token_budget: parseInt($("cfgCloudHistBudget").value, 10),
      history_max_messages: parseInt($("cfgMaxMsgs").value, 10),
    };
    updated.speech_filter = {
      enabled: $("sfEnabled").value === "true",
      threshold: Number($("sfThreshold").value),
      min_speech_seconds: Number($("sfMinSpeech").value),
      min_contiguous_seconds: Number($("sfMinContig").value),
      min_rms: Number($("sfMinRms").value),
    };
    const words = $("gateWords").value.replace(/，/g, ",").split(",").map((s) => s.trim()).filter(Boolean);
    updated.conversation_gate = {
      enabled: $("gateMode").value !== "open",
      mode: $("gateMode").value,
      wake_words: words.length ? words : ["天线宝宝", "Reachy"],
      active_window_seconds: Number($("gateWindow").value) || 45,
    };
    updated.network_tools = {
      ...(updated.network_tools || {}),
      enabled: $("netEnabled").value === "true",
      search: {
        ...(updated.network_tools?.search || {}),
        provider: $("netProvider").value.trim() || "ddgs",
        searxng_url: $("netSearx").value.trim(),
      },
    };
    updated.singing = {
      ...(updated.singing || {}),
      enabled: $("singEnabled").value === "true",
      score_root: $("singScoreRoot").value.trim() || "D:\\ReachyAI\\data\\scores",
      speaker: $("singSpeaker").value.trim() || "Gentle",
    };
    updated.dev_interface = {
      ...(updated.dev_interface || {}),
      enabled: $("devEnabled").value === "true",
      listen_host: $("devHost").value.trim() || "127.0.0.1",
      listen_port: parseInt($("devPort").value, 10) || 8078,
      allow_code_edit: $("devAllowEdit").value === "true",
    };

    const localModel = {
      ...(state.localModel || {}),
      server_path: $("rtServerPath").value.trim(),
      model_path: $("rtModelPath").value.trim(),
      mmproj_path: $("rtMmprojPath").value.trim(),
      alias: $("rtAlias").value.trim(),
      host: $("rtHost").value.trim(),
      port: parseInt($("rtPort").value, 10) || 11435,
      context_size: parseInt($("rtCtx").value, 10) || 65536,
      gpu_layers: parseInt($("rtGpuLayers").value, 10) || 99,
      cache_type_k: $("rtCacheK").value.trim(),
      cache_type_v: $("rtCacheV").value.trim(),
      parallel: parseInt($("rtParallel").value, 10) || 1,
      reasoning_budget: parseInt($("rtReasonBudget").value, 10) || 0,
      image_min_tokens: parseInt($("rtImgMin").value, 10) || 1024,
      image_max_tokens: parseInt($("rtImgMax").value, 10) || 1024,
      flash_attention: $("rtFlashAttn").value === "true",
      mmproj_offload: $("rtMmprojOffload").value === "true",
    };

    appendLog(restart ? "正在保存配置并重启服务..." : "正在保存配置...");
    const res = await invoke("save_all_config", {
      settings: updated,
      localModel,
      envKeys: state.envKeys,
      restart,
    });
    state.settings = updated;
    state.localModel = localModel;
    if (restart) {
      appendLog(res.restart_result?.output || "配置已保存并完成重启");
    } else {
      appendLog("配置已保存（重启服务后生效）");
      alert("配置已保存。运行中的服务需重启后读取新参数。");
    }
    pollStatus();
  } catch (e) {
    appendLog(`保存失败：${e}`);
    alert(`保存失败：${e}`);
  }
}

$("btnReloadSettings").onclick = loadSettings;
$("btnSaveOnly").onclick = () => saveSettings(false);
$("btnSaveRestart").onclick = () => saveSettings(true);

$("btnOpenScoreDir").onclick = () => invoke("open_external", { target: $("singScoreRoot").value.trim() || "D:\\ReachyAI\\data\\scores" });
$("btnSearchScoreWeb").onclick = () => invoke("open_external", { target: "https://www.qupu123.com/" });
$("btnOpenDevWeb").onclick = () => {
  const host = $("devHost").value.trim() === "0.0.0.0" ? "127.0.0.1" : ($("devHost").value.trim() || "127.0.0.1");
  const port = $("devPort").value.trim() || "8078";
  invoke("open_external", { target: `http://${host}:${port}/` });
};
$("btnCopyDevToken").onclick = async () => {
  if (!state.devToken) return alert("当前未生成 Token，请先启动一次网关服务。");
  try {
    await navigator.clipboard.writeText(state.devToken);
    appendLog("已复制远程调试 Token 到剪贴板");
  } catch (_) {
    prompt("远程调试 Bearer Token：", state.devToken);
  }
};

// Logs tab
async function refreshLogFile() {
  try {
    const text = await invoke("read_log_tail", {
      logName: $("selLogFile").value,
      maxLines: 150,
    });
    const box = $("fileLogBox");
    box.textContent = text;
    box.scrollTop = box.scrollHeight;
  } catch (e) {
    $("fileLogBox").textContent = `读取日志失败：${e}`;
  }
}
$("selLogFile").onchange = refreshLogFile;
$("btnRefreshLog").onclick = refreshLogFile;

// Boot
(async function init() {
  await loadSettings();
  await refreshProfiles();
  pollLive();
  pollStatus();
  setInterval(pollLive, 120);
  setInterval(pollStatus, 3000);
  setTimeout(() => {
    runActionScript("start-autonomous-agent.ps1", "APP 已启动，正在连接机器人并启动 AI 后台");
  }, 800);
})();
