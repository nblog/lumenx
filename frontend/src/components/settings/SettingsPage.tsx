"use client";

import { useState, useEffect } from "react";
import { Save, Loader2, Key, ChevronDown, ChevronRight, Settings, MessageSquareCode, Palette, Globe } from "lucide-react";
import { useTranslations } from "next-intl";
import { api, type EnvConfigPayload, type ProviderMode, type RouterProviderMode } from "@/lib/api";
import { ASPECT_RATIOS } from "@/store/projectStore";
import {
  DEFAULT_MODEL_SETTINGS,
  GLOBAL_I2V_MODELS,
  GLOBAL_R2V_MODELS,
  GLOBAL_IMAGE_MODELS,
  normalizeModelSettings,
} from "@/lib/modelCatalog";
import { useSettingsStore, type Locale, type Theme } from "@/store/settingsStore";
import { Image, Video, Layout, Check, User, Building, Box } from "lucide-react";
import GroupedModelGrid from "@/components/common/GroupedModelGrid";

type EnvConfig = EnvConfigPayload & {
  DASHSCOPE_API_KEY: string;
  ALIBABA_CLOUD_ACCESS_KEY_ID: string;
  ALIBABA_CLOUD_ACCESS_KEY_SECRET: string;
  OSS_BUCKET_NAME: string;
  OSS_ENDPOINT: string;
  OSS_BASE_PATH: string;
  KLING_PROVIDER_MODE: ProviderMode;
  VIDU_PROVIDER_MODE: ProviderMode;
  PIXVERSE_PROVIDER_MODE: ProviderMode;
  GPT_IMAGE_PROVIDER_MODE: RouterProviderMode;
  SEEDANCE_PROVIDER_MODE: RouterProviderMode;
  KLING_ACCESS_KEY: string;
  KLING_SECRET_KEY: string;
  VIDU_API_KEY: string;
  MULEROUTER_API_KEY: string;
  ROUTIN_API_KEY: string;
  MULERUN_CLI_LOGGED_IN?: boolean;
  endpoint_overrides: Record<string, string>;
};

const ENDPOINT_PROVIDERS = [
  { key: "DASHSCOPE_BASE_URL", label: "DashScope", placeholder: "https://dashscope.aliyuncs.com" },
  { key: "KLING_BASE_URL", label: "Kling", placeholder: "https://api-beijing.klingai.com/v1" },
  { key: "VIDU_BASE_URL", label: "Vidu", placeholder: "https://api.vidu.cn/ent/v2" },
  { key: "MULEROUTER_BASE_URL", label: "MuleRouter", placeholder: "https://api.mulerouter.ai" },
];

const DEFAULT_CONFIG: EnvConfig = {
  DASHSCOPE_API_KEY: "",
  ALIBABA_CLOUD_ACCESS_KEY_ID: "",
  ALIBABA_CLOUD_ACCESS_KEY_SECRET: "",
  OSS_BUCKET_NAME: "",
  OSS_ENDPOINT: "",
  OSS_BASE_PATH: "",
  KLING_PROVIDER_MODE: "dashscope",
  VIDU_PROVIDER_MODE: "dashscope",
  PIXVERSE_PROVIDER_MODE: "dashscope",
  GPT_IMAGE_PROVIDER_MODE: "mulerouter",
  SEEDANCE_PROVIDER_MODE: "mulerouter",
  KLING_ACCESS_KEY: "",
  KLING_SECRET_KEY: "",
  VIDU_API_KEY: "",
  MULEROUTER_API_KEY: "",
  ROUTIN_API_KEY: "",
  endpoint_overrides: {},
};

const normalizeProviderMode = (mode?: string): ProviderMode => (mode === "vendor" ? "vendor" : "dashscope");
const normalizeRouterProviderMode = (mode?: string): RouterProviderMode => (
  mode === "routin" ? "routin" : "mulerouter"
);

const normalizeEnvConfig = (existing: EnvConfig, data?: EnvConfigPayload): EnvConfig => ({
  ...existing,
  ...data,
  KLING_PROVIDER_MODE: normalizeProviderMode(data?.KLING_PROVIDER_MODE ?? existing.KLING_PROVIDER_MODE),
  VIDU_PROVIDER_MODE: normalizeProviderMode(data?.VIDU_PROVIDER_MODE ?? existing.VIDU_PROVIDER_MODE),
  PIXVERSE_PROVIDER_MODE: normalizeProviderMode(data?.PIXVERSE_PROVIDER_MODE ?? existing.PIXVERSE_PROVIDER_MODE),
  GPT_IMAGE_PROVIDER_MODE: normalizeRouterProviderMode(
    data?.GPT_IMAGE_PROVIDER_MODE ?? existing.GPT_IMAGE_PROVIDER_MODE
  ),
  SEEDANCE_PROVIDER_MODE: normalizeRouterProviderMode(
    data?.SEEDANCE_PROVIDER_MODE ?? existing.SEEDANCE_PROVIDER_MODE
  ),
  endpoint_overrides: data?.endpoint_overrides ?? existing.endpoint_overrides ?? {},
});

const getValidationErrors = (env: EnvConfig): string[] => {
  const errors: string[] = [];

  if (!env.DASHSCOPE_API_KEY?.trim()) {
    errors.push("DashScope API Key");
  }
  if (env.KLING_PROVIDER_MODE === "vendor") {
    if (!env.KLING_ACCESS_KEY?.trim()) {
      errors.push("Kling Access Key (vendor mode)");
    }
    if (!env.KLING_SECRET_KEY?.trim()) {
      errors.push("Kling Secret Key (vendor mode)");
    }
  }
  if (env.VIDU_PROVIDER_MODE === "vendor" && !env.VIDU_API_KEY?.trim()) {
    errors.push("Vidu API Key (vendor mode)");
  }
  if (
    (env.GPT_IMAGE_PROVIDER_MODE === "routin" || env.SEEDANCE_PROVIDER_MODE === "routin")
    && !env.ROUTIN_API_KEY?.trim()
  ) {
    errors.push("Routin API Key (Routin provider mode)");
  }

  return errors;
};

const LS_KEY_MODEL = "lumenx_default_model_settings";
const LS_KEY_PROMPT = "lumenx_default_prompt_config";

interface DefaultModelSettings {
  t2i_model: string;
  i2i_model: string;
  i2v_model: string;
  r2v_model: string;
  character_aspect_ratio: string;
  scene_aspect_ratio: string;
  prop_aspect_ratio: string;
  storyboard_aspect_ratio: string;
}

interface DefaultPromptConfig {
  storyboard_polish: string;
  video_polish: string;
  r2v_polish: string;
}

function loadFromLS<T>(key: string, fallback: T): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

export default function SettingsPage() {
  const t = useTranslations("settings");
  const { locale, theme, setLocale, setTheme } = useSettingsStore();

  // ── API Config ──
  const [config, setConfig] = useState<EnvConfig>(DEFAULT_CONFIG);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [endpointsOpen, setEndpointsOpen] = useState(false);

  // ── Default Model Settings ──
  const [modelSettings, setModelSettings] = useState<DefaultModelSettings>(() =>
    normalizeModelSettings(
      loadFromLS(LS_KEY_MODEL, DEFAULT_MODEL_SETTINGS),
      "global_settings"
    )
  );

  // ── Default Prompt Config ──
  const [promptConfig, setPromptConfig] = useState<DefaultPromptConfig>(() =>
    loadFromLS(LS_KEY_PROMPT, { storyboard_polish: "", video_polish: "", r2v_polish: "" })
  );

  useEffect(() => {
    loadConfig();
  }, []);

  const loadConfig = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const data = await api.getEnvConfig();
      setConfig((prev) => normalizeEnvConfig(prev, data));
    } catch {
      setLoadError("Failed to load configuration. Is the backend running?");
    } finally {
      setLoading(false);
    }
  };

  const handleSaveApiConfig = async () => {
    const errors = getValidationErrors(config);
    if (errors.length > 0) {
      alert(`Please fill in required fields:\n- ${errors.join("\n- ")}`);
      return;
    }

    setSaving(true);
    try {
      await api.saveEnvConfig(config);
      alert("Configuration saved successfully!");
    } catch {
      alert("Failed to save configuration.");
    } finally {
      setSaving(false);
    }
  };

  const handleChange = (key: keyof EnvConfig, value: string) => {
    setConfig((prev) => ({ ...prev, [key]: value }));
  };

  const handleEndpointChange = (envKey: string, value: string) => {
    setConfig((prev) => ({
      ...prev,
      endpoint_overrides: { ...prev.endpoint_overrides, [envKey]: value },
    }));
  };

  const handleSaveModelDefaults = () => {
    localStorage.setItem(
      LS_KEY_MODEL,
      JSON.stringify(normalizeModelSettings(modelSettings, "global_settings"))
    );
    alert("Default model settings saved!");
  };

  const handleSavePromptDefaults = () => {
    localStorage.setItem(LS_KEY_PROMPT, JSON.stringify(promptConfig));
    alert("Default prompt configuration saved!");
  };

  const inputClass =
    "w-full bg-input-bg border border-glass-border rounded-lg px-4 py-2 text-foreground placeholder-text-muted focus:outline-none focus:border-primary/50 transition-colors";
  const modeButtonClass = (active: boolean) =>
    `px-3 py-1.5 text-xs rounded-md border transition-colors font-medium ${active ? "bg-amber-500 text-white border-amber-500 shadow-sm" : "border-glass-border bg-surface text-text-secondary hover:text-foreground"}`;

  return (
    <div className="container mx-auto px-6 py-8 max-w-4xl space-y-8">
      <h1 className="text-2xl font-display font-bold text-foreground">{t("title")}</h1>

      {/* ── Section 0: Appearance ── */}
      <section className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-gradient-to-br from-violet-500/20 to-fuchsia-500/20 rounded-lg">
            <Palette size={20} className="text-violet-400" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-foreground">{t("appearance")}</h2>
          </div>
        </div>

        {/* Language */}
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Globe size={14} className="text-text-secondary" />
            <label className="text-sm font-medium text-foreground">{t("language")}</label>
          </div>
          <p className="text-xs text-text-secondary">{t("languageDesc")}</p>
          <div className="flex gap-2 mt-2">
            {([["zh", t("chinese")], ["en", t("english")]] as [Locale, string][]).map(([loc, label]) => (
              <button
                key={loc}
                onClick={() => setLocale(loc)}
                className={`px-4 py-2 text-sm rounded-lg border transition-colors ${
                  locale === loc
                    ? "border-primary/60 bg-primary/15 text-foreground"
                    : "border-glass-border bg-hover-bg text-text-secondary hover:text-foreground"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Theme */}
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Palette size={14} className="text-text-secondary" />
            <label className="text-sm font-medium text-foreground">{t("theme")}</label>
          </div>
          <p className="text-xs text-text-secondary">{t("themeDesc")}</p>
          <div className="flex gap-2 mt-2">
            {([["dark", t("themeDark")], ["light", t("themeLight")]] as [Theme, string][]).map(([th, label]) => (
              <button
                key={th}
                onClick={() => setTheme(th)}
                className={`px-4 py-2 text-sm rounded-lg border transition-colors ${
                  theme === th
                    ? "border-primary/60 bg-primary/15 text-foreground"
                    : "border-glass-border bg-hover-bg text-text-secondary hover:text-foreground"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* ── Section 1: API Configuration ── */}
      <section className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-gradient-to-br from-amber-500/20 to-orange-500/20 rounded-lg">
            <Key size={20} className="text-amber-400" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-foreground">{t("apiConfig")}</h2>
            <p className="text-xs text-text-secondary">DashScope-first setup with optional OSS mirror and provider-direct routing</p>
          </div>
        </div>

        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 size={24} className="animate-spin text-amber-400" />
            <span className="ml-2 text-text-secondary">Loading configuration...</span>
          </div>
        ) : loadError ? (
          <div className="bg-red-500/10 border border-red-500/20 rounded-lg p-4 text-sm text-red-300">
            {loadError}
          </div>
        ) : (
          <>
            <div>
              <label className="flex items-center justify-between text-sm font-medium text-text-secondary mb-2">
                <span>DashScope API Key <span className="text-red-500">*</span></span>
                <span className="text-text-muted font-normal text-xs">e.g. sk-xxx</span>
              </label>
              <input type="password" value={config.DASHSCOPE_API_KEY} onChange={(e) => handleChange("DASHSCOPE_API_KEY", e.target.value)} placeholder="Required for DashScope-first model routing" className={inputClass} />
            </div>

            <div className="bg-input-bg border border-glass-border rounded-lg p-4 space-y-4">
              <p className="text-xs text-text-secondary">Storage is local-first by default. These credentials are only needed when enabling OSS mirror.</p>
              <div>
                <label className="block text-sm font-medium text-text-secondary mb-2">Alibaba Cloud Access Key ID</label>
                <input type="password" value={config.ALIBABA_CLOUD_ACCESS_KEY_ID} onChange={(e) => handleChange("ALIBABA_CLOUD_ACCESS_KEY_ID", e.target.value)} placeholder="Optional, for OSS mirror" className={inputClass} />
              </div>
              <div>
                <label className="block text-sm font-medium text-text-secondary mb-2">Alibaba Cloud Access Key Secret</label>
                <input type="password" value={config.ALIBABA_CLOUD_ACCESS_KEY_SECRET} onChange={(e) => handleChange("ALIBABA_CLOUD_ACCESS_KEY_SECRET", e.target.value)} placeholder="Optional, for OSS mirror" className={inputClass} />
              </div>
            </div>

            <div className="pt-4 border-t border-glass-border">
              <h3 className="text-sm font-bold text-foreground mb-2">OSS Mirror (Optional)</h3>
              <p className="text-[10px] text-text-muted mb-4">Generated assets always save locally first. Configure OSS to keep an optional cloud mirror.</p>
              <div className="space-y-4">
                <div>
                  <label className="flex items-center justify-between text-sm font-medium text-text-secondary mb-2">
                    <span>OSS Bucket Name</span>
                  </label>
                  <input type="text" value={config.OSS_BUCKET_NAME} onChange={(e) => handleChange("OSS_BUCKET_NAME", e.target.value)} placeholder="your_bucket_name (optional)" className={inputClass} />
                </div>
                <div>
                  <label className="flex items-center justify-between text-sm font-medium text-text-secondary mb-2">
                    <span>OSS Endpoint</span>
                  </label>
                  <input type="text" value={config.OSS_ENDPOINT} onChange={(e) => handleChange("OSS_ENDPOINT", e.target.value)} placeholder="oss-cn-beijing.aliyuncs.com (optional)" className={inputClass} />
                </div>
                <div>
                  <label className="block text-sm font-medium text-text-secondary mb-2">OSS Base Path</label>
                  <input type="text" value={config.OSS_BASE_PATH} onChange={(e) => handleChange("OSS_BASE_PATH", e.target.value)} placeholder="lumenx" className={inputClass} />
                </div>
              </div>
            </div>

            <div className="pt-4 border-t border-glass-border">
              <h3 className="text-sm font-bold text-foreground mb-4">Kling Provider</h3>
              <div className="bg-surface border border-glass-border rounded-lg p-4 space-y-4">
                <div className="flex flex-wrap gap-2">
                  <button type="button" onClick={() => handleChange("KLING_PROVIDER_MODE", "dashscope")} className={modeButtonClass(config.KLING_PROVIDER_MODE === "dashscope")}>
                    DashScope
                  </button>
                  <button type="button" onClick={() => handleChange("KLING_PROVIDER_MODE", "vendor")} className={modeButtonClass(config.KLING_PROVIDER_MODE === "vendor")}>
                    Vendor Direct
                  </button>
                </div>
                <p className="text-xs text-text-muted">
                  DashScope mode uses your DashScope API key. Vendor-direct mode requires Kling Access Key and Secret Key.
                </p>
                {config.KLING_PROVIDER_MODE === "vendor" && (
                  <>
                    <div>
                      <label className="block text-sm font-medium text-text-secondary mb-2">Kling Access Key <span className="text-red-500">*</span></label>
                      <input type="password" value={config.KLING_ACCESS_KEY} onChange={(e) => handleChange("KLING_ACCESS_KEY", e.target.value)} placeholder="Kling API Access Key" className={inputClass} />
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-text-secondary mb-2">Kling Secret Key <span className="text-red-500">*</span></label>
                      <input type="password" value={config.KLING_SECRET_KEY} onChange={(e) => handleChange("KLING_SECRET_KEY", e.target.value)} placeholder="Kling API Secret Key" className={inputClass} />
                    </div>
                  </>
                )}
              </div>
            </div>

            <div className="pt-4 border-t border-glass-border">
              <h3 className="text-sm font-bold text-foreground mb-4">Vidu Provider</h3>
              <div className="bg-input-bg border border-glass-border rounded-lg p-4 space-y-4">
                <div className="flex flex-wrap gap-2">
                  <button type="button" onClick={() => handleChange("VIDU_PROVIDER_MODE", "dashscope")} className={modeButtonClass(config.VIDU_PROVIDER_MODE === "dashscope")}>
                    DashScope
                  </button>
                  <button type="button" onClick={() => handleChange("VIDU_PROVIDER_MODE", "vendor")} className={modeButtonClass(config.VIDU_PROVIDER_MODE === "vendor")}>
                    Vendor Direct
                  </button>
                </div>
                <p className="text-xs text-text-muted">
                  DashScope mode uses your DashScope API key. Vendor-direct mode requires a Vidu API key.
                </p>
                {config.VIDU_PROVIDER_MODE === "vendor" && (
                  <div>
                    <label className="block text-sm font-medium text-text-secondary mb-2">Vidu API Key <span className="text-red-500">*</span></label>
                    <input type="password" value={config.VIDU_API_KEY} onChange={(e) => handleChange("VIDU_API_KEY", e.target.value)} placeholder="Vidu API Key" className={inputClass} />
                  </div>
                )}
              </div>
            </div>

            {/* MuleRun / MuleRouter */}
            <div className="pt-4 border-t border-glass-border">
              <h3 className="text-sm font-bold text-foreground mb-4">MuleRun / MuleRouter</h3>
              <div className="bg-input-bg border border-glass-border rounded-lg p-4 space-y-4">
                <div className="space-y-3">
                  <h4 className="text-sm font-medium text-text-secondary">MuleRun / MuleRouter</h4>
                  <p className="text-xs text-text-secondary/60">用于 Seedance 2.0 视频生成和 GPT-Image-2 图片生成</p>

                  {/* One-click login button */}
                  {!config.MULEROUTER_API_KEY && !config.MULERUN_CLI_LOGGED_IN && (
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          await api.triggerMulerunLogin();
                          const poll = setInterval(async () => {
                            try {
                              const env = await api.getEnvConfig();
                              if (env.MULERUN_CLI_LOGGED_IN) {
                                clearInterval(poll);
                                setConfig((c) => ({ ...c, MULERUN_CLI_LOGGED_IN: true }));
                              }
                            } catch { /* silent */ }
                          }, 3000);
                          setTimeout(() => clearInterval(poll), 120000);
                        } catch (err: any) {
                          alert(err?.response?.data?.detail || '登录失败');
                        }
                      }}
                      className="w-full py-2.5 rounded-lg bg-primary text-white text-sm font-medium hover:bg-primary/90 transition-colors"
                    >
                      一键登录 MuleRun
                    </button>
                  )}
                  {!config.MULEROUTER_API_KEY && config.MULERUN_CLI_LOGGED_IN && (
                    <div className="flex items-center gap-3">
                      <div className="flex items-center gap-2 text-sm text-green-400">
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" /></svg>
                        MuleRun 已登录
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await api.triggerMulerunLogin();
                          } catch (err: any) {
                            alert(err?.response?.data?.detail || '登录失败');
                          }
                        }}
                        className="text-xs text-text-secondary hover:text-foreground transition-colors underline underline-offset-2"
                      >
                        重新登录
                      </button>
                    </div>
                  )}

                  <div>
                    <label className="block text-xs text-text-secondary mb-1">API Key</label>
                    <input
                      type="password"
                      value={config.MULEROUTER_API_KEY}
                      onChange={(e) => handleChange("MULEROUTER_API_KEY", e.target.value)}
                      placeholder="muk-..."
                      className="glass-input w-full"
                    />
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    <div className="space-y-2">
                      <label className="block text-xs text-text-secondary">GPT Image Provider</label>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => handleChange("GPT_IMAGE_PROVIDER_MODE", "mulerouter")}
                          className={modeButtonClass(config.GPT_IMAGE_PROVIDER_MODE === "mulerouter")}
                        >
                          MuleRouter
                        </button>
                        <button
                          type="button"
                          onClick={() => handleChange("GPT_IMAGE_PROVIDER_MODE", "routin")}
                          className={modeButtonClass(config.GPT_IMAGE_PROVIDER_MODE === "routin")}
                        >
                          Routin
                        </button>
                      </div>
                    </div>
                    <div className="space-y-2">
                      <label className="block text-xs text-text-secondary">Seedance Provider</label>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => handleChange("SEEDANCE_PROVIDER_MODE", "mulerouter")}
                          className={modeButtonClass(config.SEEDANCE_PROVIDER_MODE === "mulerouter")}
                        >
                          MuleRouter
                        </button>
                        <button
                          type="button"
                          onClick={() => handleChange("SEEDANCE_PROVIDER_MODE", "routin")}
                          className={modeButtonClass(config.SEEDANCE_PROVIDER_MODE === "routin")}
                        >
                          Routin
                        </button>
                      </div>
                    </div>
                  </div>
                  {(config.GPT_IMAGE_PROVIDER_MODE === "routin" || config.SEEDANCE_PROVIDER_MODE === "routin") && (
                    <div>
                      <label className="block text-xs text-text-secondary mb-1">Routin API Key</label>
                      <input
                        type="password"
                        value={config.ROUTIN_API_KEY}
                        onChange={(e) => handleChange("ROUTIN_API_KEY", e.target.value)}
                        placeholder="ak-..."
                        className="glass-input w-full"
                      />
                    </div>
                  )}
                  <details className="group">
                    <summary className="text-xs text-primary cursor-pointer hover:underline flex items-center gap-1">
                      <svg className="w-3 h-3 transition-transform group-open:rotate-90" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" /></svg>
                      手动获取 Key
                    </summary>
                    <div className="mt-2 space-y-2 pl-4 border-l border-glass-border">
                      <div className="flex items-center gap-2 text-xs text-text-secondary">
                        <span className="shrink-0 w-5 h-5 rounded-full bg-primary/20 text-primary flex items-center justify-center text-[10px] font-bold">1</span>
                        <span>安装 CLI</span>
                        <code className="ml-auto px-2 py-0.5 bg-glass rounded text-[11px] font-mono select-all cursor-pointer" onClick={(e) => { navigator.clipboard.writeText('npm i -g @mulerunai/cli'); const el = e.currentTarget; el.style.outline = '1px solid var(--color-primary)'; setTimeout(() => el.style.outline = '', 800); }}>npm i -g @mulerunai/cli</code>
                      </div>
                      <div className="flex items-center gap-2 text-xs text-text-secondary">
                        <span className="shrink-0 w-5 h-5 rounded-full bg-primary/20 text-primary flex items-center justify-center text-[10px] font-bold">2</span>
                        <span>浏览器登录</span>
                        <code className="ml-auto px-2 py-0.5 bg-glass rounded text-[11px] font-mono select-all cursor-pointer" onClick={(e) => { navigator.clipboard.writeText('mulerun login'); const el = e.currentTarget; el.style.outline = '1px solid var(--color-primary)'; setTimeout(() => el.style.outline = '', 800); }}>mulerun login</code>
                      </div>
                      <div className="flex items-center gap-2 text-xs text-text-secondary">
                        <span className="shrink-0 w-5 h-5 rounded-full bg-primary/20 text-primary flex items-center justify-center text-[10px] font-bold">3</span>
                        <span>复制 Key</span>
                        <code className="ml-auto px-2 py-0.5 bg-glass rounded text-[11px] font-mono select-all cursor-pointer" onClick={(e) => { navigator.clipboard.writeText('mulerun studio config'); const el = e.currentTarget; el.style.outline = '1px solid var(--color-primary)'; setTimeout(() => el.style.outline = '', 800); }}>mulerun studio config</code>
                      </div>
                      <p className="text-[11px] text-text-secondary/50 mt-1">Key 格式为 muk-...，粘贴到上方输入框即可。本地开发如已登录 CLI，无需填写。</p>
                    </div>
                  </details>
                </div>
              </div>
            </div>

            <div className="pt-4 border-t border-glass-border">
              <button type="button" onClick={() => setEndpointsOpen(!endpointsOpen)} className="flex items-center gap-2 text-sm font-medium text-text-secondary hover:text-foreground transition-colors">
                {endpointsOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                Advanced: API Endpoints
              </button>
              {endpointsOpen && (
                <div className="mt-4 space-y-4">
                  <p className="text-xs text-text-muted">Custom API endpoint URLs. Leave empty to use defaults. Overrides are preserved regardless of provider mode.</p>
                  {ENDPOINT_PROVIDERS.map(({ key, label, placeholder }) => (
                    <div key={key}>
                      <label className="flex items-center justify-between text-sm font-medium text-text-secondary mb-2">
                        <span>{label} Base URL</span>
                        <span className="text-text-muted font-normal text-xs">{placeholder}</span>
                      </label>
                      <input type="text" value={config.endpoint_overrides[key] || ""} onChange={(e) => handleEndpointChange(key, e.target.value)} placeholder={placeholder} className={inputClass + " text-sm"} />
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="flex justify-end">
              <button
                onClick={handleSaveApiConfig}
                disabled={saving || loading}
                className="flex items-center gap-2 px-4 py-2 bg-gradient-to-r from-amber-600 to-orange-600 hover:from-amber-500 hover:to-orange-500 text-foreground text-sm font-medium rounded-lg transition-all disabled:opacity-50"
              >
                {saving ? <Loader2 size={16} className="animate-spin" /> : <Save size={16} />}
                {saving ? "Saving..." : "Save Configuration"}
              </button>
            </div>
          </>
        )}
      </section>

      {/* ── Section 2: Default Model Settings ── */}
      <section className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-gradient-to-br from-blue-500/20 to-purple-500/20 rounded-lg">
            <Settings size={20} className="text-blue-400" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-foreground">{t("defaultModels")}</h2>
            <p className="text-xs text-text-secondary">Default models and aspect ratios for new projects</p>
          </div>
        </div>

        <div className="space-y-5">
          <div className="flex items-center gap-2 text-sm font-bold text-foreground">
            <Image size={16} className="text-green-400" />
            <span>Text-to-Image Model</span>
          </div>
          <GroupedModelGrid
            models={GLOBAL_IMAGE_MODELS}
            selectedId={modelSettings.t2i_model}
            onSelect={(id) => setModelSettings((s) => ({ ...s, t2i_model: id }))}
          />

          <div className="grid grid-cols-3 gap-4">
            {(
              [
                { key: "character_aspect_ratio" as const, label: "Character", icon: User },
                { key: "scene_aspect_ratio" as const, label: "Scene", icon: Building },
                { key: "prop_aspect_ratio" as const, label: "Prop", icon: Box },
              ] as const
            ).map(({ key, label, icon: Icon }) => (
              <div key={key} className="space-y-2">
                <div className="flex items-center gap-1 text-xs text-text-secondary"><Icon size={12} /><label>{label}</label></div>
                <div className="space-y-1">
                  {ASPECT_RATIOS.map((ratio) => (
                    <button key={ratio.id} onClick={() => setModelSettings((s) => ({ ...s, [key]: ratio.id }))} className={`w-full flex flex-col items-center py-2 px-2 rounded border transition-all ${modelSettings[key] === ratio.id ? "border-green-500/50 bg-green-500/10" : "border-glass-border hover:border-glass-border bg-glass"}`}>
                      <span className="text-xs font-medium text-foreground">{ratio.name}</span>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-glass-border pt-4">
            <div className="flex items-center gap-2 text-sm font-bold text-foreground">
              <Layout size={16} className="text-blue-400" />
              <span>Storyboard (Image-to-Image)</span>
            </div>
            <GroupedModelGrid
              models={GLOBAL_IMAGE_MODELS}
              selectedId={modelSettings.i2i_model}
              onSelect={(id) => setModelSettings((s) => ({ ...s, i2i_model: id }))}
              className="mt-3"
            />
            <div className="mt-3 space-y-2">
              <label className="text-xs text-text-secondary">Storyboard Aspect Ratio</label>
              <div className="grid grid-cols-3 gap-2">
                {ASPECT_RATIOS.map((ratio) => (
                  <button key={ratio.id} onClick={() => setModelSettings((s) => ({ ...s, storyboard_aspect_ratio: ratio.id }))} className={`flex flex-col items-center p-3 rounded-lg border transition-all ${modelSettings.storyboard_aspect_ratio === ratio.id ? "border-blue-500/50 bg-blue-500/10" : "border-glass-border hover:border-glass-border bg-glass"}`}>
                    <span className="text-sm font-medium text-foreground">{ratio.name}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="border-t border-glass-border pt-4">
            <div className="flex items-center gap-2 text-sm font-bold text-foreground">
              <Video size={16} className="text-purple-400" />
              <span>Motion (Image-to-Video)</span>
            </div>
            <GroupedModelGrid
              models={GLOBAL_I2V_MODELS}
              selectedId={modelSettings.i2v_model}
              onSelect={(id) => setModelSettings((s) => ({ ...s, i2v_model: id }))}
              className="mt-3"
            />
          </div>

          <div className="border-t border-glass-border pt-4">
            <div className="flex items-center gap-2 text-sm font-bold text-foreground">
              <Video size={16} className="text-purple-400" />
              <span>R2V · 参考生视频</span>
            </div>
            <GroupedModelGrid
              models={GLOBAL_R2V_MODELS}
              selectedId={modelSettings.r2v_model}
              onSelect={(id) => setModelSettings((s) => ({ ...s, r2v_model: id }))}
              className="mt-3"
            />
          </div>
        </div>

        <div className="flex justify-end">
          <button onClick={handleSaveModelDefaults} className="flex items-center gap-2 px-4 py-2 bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-500 hover:to-purple-500 text-foreground text-sm font-medium rounded-lg transition-all">
            <Save size={16} />
            Save Defaults
          </button>
        </div>
      </section>

      {/* ── Section 3: Default Prompt Config ── */}
      <section className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-purple-500/20 rounded-lg">
            <MessageSquareCode size={20} className="text-purple-400" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-foreground">{t("defaultPrompts")}</h2>
            <p className="text-xs text-text-secondary">Default system prompts for new projects (leave empty for built-in defaults)</p>
          </div>
        </div>

        {(
          [
            { key: "storyboard_polish" as const, label: "Storyboard Polish", desc: "System prompt for storyboard/image prompt polishing" },
            { key: "video_polish" as const, label: "Video I2V Polish", desc: "System prompt for Image-to-Video prompt polishing" },
            { key: "r2v_polish" as const, label: "Video R2V Polish", desc: "System prompt for Reference-to-Video prompt polishing" },
          ] as const
        ).map((section) => (
          <div key={section.key} className="space-y-2">
            <h3 className="text-sm font-bold text-foreground">{section.label}</h3>
            <p className="text-[10px] text-text-muted">{section.desc}</p>
            <textarea
              value={promptConfig[section.key]}
              onChange={(e) => setPromptConfig((prev) => ({ ...prev, [section.key]: e.target.value }))}
              placeholder="Leave empty to use system default..."
              className="w-full h-32 bg-input-bg border border-glass-border rounded-lg p-3 text-xs text-text-secondary resize-y focus:outline-none focus:border-purple-500/50 font-mono placeholder-text-muted"
            />
          </div>
        ))}

        <div className="flex justify-end">
          <button onClick={handleSavePromptDefaults} className="px-6 py-2 text-sm font-medium bg-purple-600 hover:bg-purple-500 text-foreground rounded-lg transition-colors flex items-center gap-2">
            <Save size={16} />
            Save Defaults
          </button>
        </div>
      </section>

      <div className="pb-8" />
    </div>
  );
}
