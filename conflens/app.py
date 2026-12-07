"""NiceGUI front-end for the conference paper analyzer."""

from __future__ import annotations

import asyncio
import html
import json
import os
import time
from typing import Optional

from nicegui import ui

from . import view
from .cache import default_cache_dir
from .llm import DEFAULT_MODELS, MODEL_SUGGESTIONS, PROVIDERS, env_key_for
from .models import AnalysisResult
from .pipeline import AnalysisConfig, Progress, run_analysis
from .sources import SOURCES, auth_fields
from .view import TOPIC_COLORS  # shared with the Gradio front-end

# Sober, professional palette ------------------------------------------------
PRIMARY = "#1f4e79"   # deep navy
ACCENT = "#2b6cb0"
INK = "#1a202c"
MUTED = "#64748b"
LINE = "#e2e8f0"

PAGE_BG = "#f5f7fb"

_CACHE_DIR = default_cache_dir()
_REPO_URL = "https://github.com/picaultj/conflens"

_STYLE = """<style>
.ca-card{border:1px solid %(line)s;border-radius:12px;background:#fff;
  box-shadow:0 1px 3px rgba(16,24,40,.06);}
.ca-muted{color:%(muted)s;}
.ca-badge{display:inline-flex;align-items:center;gap:3px;background:%(accent)s;color:#fff;
  border-radius:6px;padding:2px 8px;font-size:.72rem;font-weight:600;text-decoration:none;
  white-space:nowrap;}
.ca-badge .q-icon{font-size:.9rem;}
a.ca-title{color:%(ink)s;font-weight:600;text-decoration:none;}
a.ca-title:hover{color:%(accent)s;text-decoration:underline;}
mark{background:#fde68a;color:inherit;padding:0 1px;border-radius:2px;}
.ca-logo{width:38px;height:38px;border-radius:10px;background:rgba(255,255,255,.16);
  display:flex;align-items:center;justify-content:center;color:#fff;}
/* 12-column form grid: every field lines up; collapses to one column on phones. */
.ca-grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:14px 16px;
  width:100%%;align-items:center;}
.ca-grid>.s3{grid-column:span 3}.ca-grid>.s4{grid-column:span 4}
.ca-grid>.s5{grid-column:span 5}.ca-grid>.s6{grid-column:span 6}
.ca-grid>.s7{grid-column:span 7}.ca-grid>.s8{grid-column:span 8}
.ca-grid>.s12{grid-column:1/-1}
@media (max-width:760px){.ca-grid>*{grid-column:1/-1 !important}}
.ca-section{display:flex;align-items:center;gap:8px;margin:4px 0 2px;color:%(muted)s;
  font-size:.74rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;}
.ca-section .q-icon{color:%(accent)s;font-size:1.15rem;}
.ca-section::after{content:"";flex:1;height:1px;background:%(line)s;margin-left:6px;}
.ca-field-icon{color:%(muted)s;}
/* Slider styled as a dense outlined field so it lines up with the inputs. */
.ca-slider{display:flex;align-items:center;gap:10px;height:40px;padding:0 12px;
  border:1px solid rgba(0,0,0,.24);border-radius:4px;}
.ca-slider:hover{border-color:rgba(0,0,0,.87);}
.ca-hint{display:flex;align-items:flex-start;gap:6px;font-size:.78rem;color:%(muted)s;}
.ca-hint .q-icon{font-size:1rem;margin-top:1px;}
.ca-actions{border-top:1px solid %(line)s;margin-top:6px;padding-top:14px;}
.ca-abstract-head{padding:0 !important;min-height:28px !important;font-size:.8rem;
  font-weight:600;color:%(accent)s;}
.ca-stat{display:flex;align-items:center;gap:12px;}
.ca-stat-icon{width:42px;height:42px;border-radius:10px;display:flex;align-items:center;
  justify-content:center;background:#e8f0fb;color:%(accent)s;}
</style>""" % {"line": LINE, "muted": MUTED, "accent": ACCENT, "ink": INK}


def _icon_slot(widget, icon: str):
    """Put a leading icon inside a Quasar field (input/select/number)."""
    with widget.add_slot("prepend"):
        ui.icon(icon).classes("ca-field-icon")
    return widget


def _section(icon: str, title: str) -> None:
    with ui.element("div").classes("ca-section s12"):
        ui.icon(icon)
        ui.label(title)


class AnalyzerUI:
    def __init__(self) -> None:
        self.progress = Progress()
        self.result: Optional[AnalysisResult] = None
        self.timer: Optional[ui.timer] = None
        self.running = False

        # widgets populated in build()
        self.run_btn: Optional[ui.button] = None
        self.progress_card: Optional[ui.card] = None
        self.bar: Optional[ui.linear_progress] = None
        self.status_label: Optional[ui.label] = None
        self.log_area: Optional[ui.log] = None
        self.cancel_btn: Optional[ui.button] = None
        self.elapsed_label: Optional[ui.label] = None
        self._t0: float = 0.0
        self.results_container: Optional[ui.column] = None
        self.chart_container: Optional[ui.column] = None
        self.topics_container: Optional[ui.column] = None
        self.filter_status: Optional[ui.label] = None
        # results-view controls (populated when results are rendered)
        self.search: Optional[ui.input] = None
        self.global_toggle: Optional[ui.switch] = None
        self.sort_select: Optional[ui.select] = None
        self.author_select: Optional[ui.select] = None
        self.conf_view: Optional[ui.slider] = None
        self.conf_view_label: Optional[ui.label] = None
        # Source-credential inputs, keyed by env-var name (populated per source).
        self.auth_container: Optional[ui.column] = None
        self.auth_inputs: dict = {}

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def build(self) -> None:
        ui.colors(primary=PRIMARY)
        ui.query("body").style(f"background-color:{PAGE_BG}; color:{INK};")
        ui.add_head_html(_STYLE)

        # Header
        with ui.header().classes("items-center justify-between no-wrap").style(
            f"background:linear-gradient(90deg,{PRIMARY} 0%,{ACCENT} 100%);"
            "box-shadow:0 2px 6px rgba(16,24,40,.12); padding:12px 28px;"
        ):
            with ui.row().classes("items-center no-wrap").style("gap:12px;"):
                with ui.element("div").classes("ca-logo"):
                    ui.icon("travel_explore").style("font-size:24px;")
                with ui.column().classes("gap-0"):
                    ui.label("ConfLens").classes("text-white").style(
                        "font-weight:800; font-size:1.25rem; line-height:1.1; letter-spacing:.01em;"
                    )
                    ui.label("Browse · classify by theme · discover topics").classes(
                        "text-white"
                    ).style("opacity:.8; font-size:.78rem;")
            with ui.row().classes("items-center no-wrap").style("gap:4px;"):
                ui.button(
                    icon="menu_book",
                    on_click=lambda: ui.navigate.to(_REPO_URL + "#readme", new_tab=True),
                ).props("flat round dense color=white").tooltip("Documentation")
                ui.button(
                    icon="code", on_click=lambda: ui.navigate.to(_REPO_URL, new_tab=True)
                ).props("flat round dense color=white").tooltip("Source on GitHub")

        with ui.column().classes("w-full items-center").style("padding:24px 12px;"):
            with ui.column().style("width:100%; max-width:1080px; gap:18px;"):
                self._build_config()
                self._build_progress()
                self.results_container = ui.column().style("width:100%; gap:18px;")

    def _build_config(self) -> None:
        field = "outlined dense"
        with ui.card().classes("w-full ca-card").style("padding:20px 22px;"):
            with ui.row().classes("items-center").style("gap:8px;"):
                ui.icon("tune").style(f"color:{PRIMARY}; font-size:1.3rem;")
                ui.label("Configuration").style(
                    f"font-weight:700; color:{INK}; font-size:1.05rem;"
                )

            with ui.element("div").classes("ca-grid"):
                # -- Conference ------------------------------------------------
                _section("event", "Conference")
                self.source = _icon_slot(
                    ui.select(
                        {k: v["label"] for k, v in SOURCES.items()},
                        value="aclanthology",
                        label="Source",
                    ).props(field).classes("s3"),
                    "library_books",
                )
                self.base_url = _icon_slot(
                    ui.input(
                        SOURCES["aclanthology"]["base_label"],
                        value=SOURCES["aclanthology"]["base"],
                    ).props(field).classes("s5"),
                    "link",
                )
                self.event = _icon_slot(
                    ui.input(
                        SOURCES["aclanthology"]["target_label"],
                        value=SOURCES["aclanthology"]["target"],
                    ).props(field).classes("s4"),
                    "calendar_month",
                )
                self.source.on_value_change(lambda e: self._on_source_change(e.value))
                # Source-credential fields — rendered only for sources that need them
                # (e.g. OpenReview); public sources (ACL, EMNLP, IJCAI, …) show nothing.
                self.auth_container = ui.element("div").classes("s12")
                self._render_auth_fields("aclanthology")

                # -- Theme -----------------------------------------------------
                _section("label", "Theme")
                self.theme = _icon_slot(
                    ui.input("Theme", value="Agentic AI").props(field).classes("s4"),
                    "sell",
                )
                self.theme_definition = _icon_slot(
                    ui.input(
                        "Theme definition (optional)",
                        placeholder="Clarify what counts as this theme — what to include / exclude",
                    ).props(field).classes("s8"),
                    "notes",
                )

                # -- Language model --------------------------------------------
                _section("smart_toy", "Language model")
                self.provider = _icon_slot(
                    ui.select(PROVIDERS, value="litellm", label="LLM provider")
                    .props(field)
                    .classes("s3"),
                    "cloud",
                )
                self.model = _icon_slot(
                    ui.input("Model", value=DEFAULT_MODELS["litellm"]).props(field).classes("s3"),
                    "psychology",
                )
                self.llm_base_url = _icon_slot(
                    ui.input(
                        "LLM endpoint (LiteLLM / OpenAI-compatible)",
                        value=os.environ.get("OPENAI_BASE_URL", ""),
                    ).props(field + " clearable").classes("s6"),
                    "dns",
                )
                self.api_key = _icon_slot(
                    ui.input("API key (optional — overrides env var)", value="")
                    .props(field + " type=password clearable")
                    .classes("s6"),
                    "key",
                )
                with ui.element("div").classes("ca-hint s6"):
                    self.key_hint_icon = ui.icon("info")
                    self.key_hint = ui.label("")
                self.provider.on_value_change(lambda e: self._on_provider_change(e.value))
                self._on_provider_change("litellm")

                # -- Analysis --------------------------------------------------
                _section("insights", "Analysis")
                self.backend = _icon_slot(
                    ui.select(
                        {"llm": "LLM topics", "bertopic": "BERTopic"},
                        value="llm",
                        label="Topic engine",
                    ).props(field).classes("s3"),
                    "category",
                )
                self.max_papers = _icon_slot(
                    ui.number("Max papers to scan", value=150, min=1, max=10000, step=10)
                    .props(field)
                    .classes("s3"),
                    "description",
                )
                self.n_topics = _icon_slot(
                    ui.number("Target number of topics", value=8, min=2, max=20, step=1)
                    .props(field)
                    .classes("s3"),
                    "hub",
                )
                with ui.element("div").classes("ca-slider s3") as conf_box:
                    ui.icon("verified").classes("ca-field-icon")
                    ui.label("Min. conf.").classes("ca-muted").style(
                        "font-size:.8rem; white-space:nowrap;"
                    )
                    self.min_conf = ui.slider(min=0, max=1, step=0.05, value=0.5).style(
                        "flex:1; min-width:60px;"
                    )
                    self.conf_label = ui.label("0.50").style(
                        f"font-weight:600; color:{PRIMARY}; font-size:.85rem; "
                        "font-variant-numeric:tabular-nums;"
                    )
                    self.min_conf.on_value_change(
                        lambda e: self.conf_label.set_text(f"{e.value:.2f}")
                    )
                conf_box.tooltip("Only papers judged relevant with at least this confidence")

            # -- Actions -------------------------------------------------------
            with ui.row().classes("w-full items-center justify-between ca-actions").style(
                "gap:12px; flex-wrap:wrap;"
            ):
                self.refresh = ui.checkbox("Refresh from source (ignore cache)", value=False)
                self.refresh.tooltip(
                    "Scraped listings/abstracts AND classification results are cached on "
                    "disk and reused across runs (re-running the same theme + model is "
                    "instant). Tick this to refetch and re-classify from scratch."
                )
                with ui.row().classes("items-center").style("gap:10px;"):
                    # Hidden uploader driven by a regular button, so the action bar
                    # stays one tidy row instead of Quasar's tall uploader widget.
                    self.load_upload = ui.upload(
                        on_upload=self._load_run, auto_upload=True
                    ).props("accept=.json").style("display:none;")
                    ui.button(
                        "Load saved run",
                        icon="upload_file",
                        on_click=lambda: self.load_upload.run_method("pickFiles"),
                    ).props("outline no-caps").tooltip(
                        "Reload a run you saved earlier with the JSON export — no re-analysis."
                    )
                    self.run_btn = ui.button(
                        "Analyze", icon="play_arrow", on_click=self.start
                    ).props("unelevated no-caps").style("padding:0 22px;")

    async def _load_run(self, e) -> None:
        """Restore a previously saved run (JSON export) and render it — no re-run."""
        try:
            if hasattr(e, "file"):  # NiceGUI ≥ 3: async file object
                raw = await e.file.read()
            else:  # NiceGUI 2: file-like ``content``
                raw = e.content.read()
            data = json.loads(raw.decode("utf-8"))
            result = AnalysisResult.from_dict(data)
        except Exception as ex:  # malformed / wrong file
            ui.notify(f"Could not load run: {ex}", type="negative", multi_line=True)
            return
        finally:
            self.load_upload.reset()
        if not result.relevant_papers and not result.topics:
            ui.notify("That file doesn't look like a saved analysis run.", type="warning")
            return
        self.result = result
        if self.progress_card:
            self.progress_card.style("display:none;")
        ui.notify(
            f"Loaded run: “{result.theme}” · {len(result.relevant_papers)} papers.",
            type="positive",
        )
        self._render_results(result)

    def _on_source_change(self, source: str) -> None:
        """Prefill the base URL / target and relabel them for the chosen source."""
        cfg = SOURCES.get(source)
        if not cfg:
            return
        self.base_url.set_value(cfg["base"])
        self.base_url.props(f'label="{cfg["base_label"]}"')
        self.event.set_value(cfg["target"])
        self.event.props(f'label="{cfg["target_label"]}"')
        self._render_auth_fields(source)

    def _render_auth_fields(self, source: str) -> None:
        """(Re)build the credential inputs — only for sources that need them."""
        fields = auth_fields(source)
        self.auth_container.clear()
        self.auth_inputs = {}
        if not fields:
            self.auth_container.style("display:none;")
            return
        self.auth_container.style("display:flex;")
        label = SOURCES.get(source, {}).get("label", source)
        span = "s4" if len(fields) >= 3 else "s6"
        with self.auth_container, ui.element("div").classes("ca-grid").style(
            "background:#f8fafc; border:1px dashed #cbd5e1; border-radius:10px; padding:12px 14px;"
        ):
            with ui.element("div").classes("ca-hint s12").style(
                f"color:{INK}; font-weight:600; font-size:.82rem;"
            ):
                ui.icon("lock").style(f"color:{ACCENT};")
                ui.label(f"{label} — authentication")
            for f in fields:
                props = "outlined dense clearable bg-color=white"
                if f.get("secret"):
                    props += " type=password"
                icon = "password" if f.get("secret") else (
                    "vpn_key" if "TOKEN" in f["env"] else "person"
                )
                inp = _icon_slot(ui.input(f["label"]).props(props).classes(span), icon)
                if f.get("help"):
                    inp.tooltip(f["help"])
                self.auth_inputs[f["env"]] = inp
            with ui.element("div").classes("ca-hint s12"):
                ui.icon("info")
                ui.label(
                    "Leave a field blank to use its environment variable if set "
                    f"({', '.join(f['env'] for f in fields)})."
                )

    def _on_provider_change(self, provider: str) -> None:
        """Update the default model, endpoint relevance and key hint per provider."""
        self.model.set_value(DEFAULT_MODELS.get(provider, ""))
        suggestions = ", ".join(MODEL_SUGGESTIONS.get(provider, []))
        self.model.props(f'placeholder="{suggestions}"')
        needs_endpoint = provider == "litellm"
        self.llm_base_url.props(
            "outlined dense clearable"
            + (" required" if needs_endpoint else "")
        )
        has_env = bool(env_key_for(provider))
        env_var = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "litellm": "LITELLM_API_KEY / OPENAI_API_KEY",
        }.get(provider, "")
        parts = [f"Models e.g.: {suggestions}." if suggestions else ""]
        if has_env:
            parts.append(f"Using {env_var} from the environment.")
        else:
            parts.append(f"No {env_var} found — set it or fill the API key field.")
        if needs_endpoint:
            parts.append("LiteLLM: set your endpoint.")
        self.key_hint.set_text("  ".join(p for p in parts if p))
        self.key_hint_icon.set_name("check_circle" if has_env else "warning_amber")
        self.key_hint_icon.style(f"color:{'#2f855a' if has_env else '#b7791f'};")

    def _build_progress(self) -> None:
        self.progress_card = ui.card().classes("w-full ca-card").style(
            "padding:18px; display:none;"
        )
        with self.progress_card:
            with ui.row().classes("w-full items-center justify-between").style("gap:12px;"):
                self.status_label = ui.label("").style(f"font-weight:600; color:{INK};")
                with ui.row().classes("items-center").style("gap:10px;"):
                    self.elapsed_label = ui.label("").classes("ca-muted").style(
                        "font-size:.8rem; font-variant-numeric:tabular-nums;"
                    )
                    self.cancel_btn = ui.button(
                        "Cancel", icon="stop", on_click=self._cancel
                    ).props("outline dense color=negative")
            self.bar = ui.linear_progress(value=0, show_value=False).props("rounded")
            with ui.expansion("Activity log").classes("w-full").style("margin-top:4px;"):
                self.log_area = ui.log(max_lines=200).classes("w-full").style(
                    "height:160px; font-family:ui-monospace,monospace; font-size:.78rem;"
                )

    # ------------------------------------------------------------------ #
    # Run lifecycle
    # ------------------------------------------------------------------ #
    def _validate(self) -> Optional[str]:
        """Return a user-facing error if the form isn't ready to run, else None."""
        if not (self.model.value or "").strip():
            return "Please set a model before running."
        if not (self.event.value or "").strip():
            return "Please set the event / accepted-papers target."
        if self.provider.value == "litellm" and not (self.llm_base_url.value or "").strip():
            return "LiteLLM needs an LLM endpoint — fill the “LLM endpoint” field."
        return None

    async def start(self) -> None:
        if self.running:
            return

        # Validate inputs before doing any work.
        error = self._validate()
        if error:
            ui.notify(error, type="warning")
            return

        self.running = True
        self.progress = Progress()
        self.result = None
        self._logged = 0
        self._t0 = time.monotonic()
        self.run_btn.props("loading")
        self.cancel_btn.props(remove="disable")
        self.results_container.clear()
        self.progress_card.style("display:block;")
        self.bar.set_value(0)
        self.status_label.set_text("Starting…")
        self.elapsed_label.set_text("0:00")
        self.log_area.clear()

        source_auth = {
            env: (inp.value or "").strip()
            for env, inp in self.auth_inputs.items()
            if (inp.value or "").strip()
        }
        cfg = AnalysisConfig(
            source=self.source.value,
            base_url=self.base_url.value.strip(),
            event=self.event.value.strip(),
            theme=self.theme.value.strip() or "Agentic AI",
            theme_definition=(self.theme_definition.value or "").strip(),
            provider=self.provider.value,
            model=(self.model.value or "").strip(),
            llm_base_url=(self.llm_base_url.value or "").strip(),
            api_key=(self.api_key.value or "").strip(),
            max_papers=int(self.max_papers.value or 150),
            n_topics=int(self.n_topics.value or 8),
            min_confidence=float(self.min_conf.value),
            topic_backend=self.backend.value,
            refresh=bool(self.refresh.value),
            source_auth=source_auth,
        )

        self.timer = ui.timer(0.25, self._tick)
        try:
            self.result = await asyncio.to_thread(
                run_analysis, cfg, self.progress, _CACHE_DIR
            )
        except Exception as e:  # surface any failure to the user
            self.progress.error = str(e)
        finally:
            if self.timer:
                self.timer.cancel()
            self._tick()  # final flush
            self.running = False
            self.run_btn.props(remove="loading")
            self.cancel_btn.props("disable")

        if self.progress.error:
            self.status_label.set_text(f"Error: {self.progress.error}")
            ui.notify(self.progress.error, type="negative", multi_line=True)
            return
        if self.progress.cancelled:
            self.status_label.set_text("Cancelled.")
            ui.notify("Analysis cancelled.", type="info")
            return
        if self.result:
            self._render_results(self.result)

    def _cancel(self) -> None:
        if self.running:
            self.progress.cancelled = True
            self.status_label.set_text("Cancelling…")
            self.cancel_btn.props("disable")

    def _tick(self) -> None:
        # flush new log lines
        while self._logged < len(self.progress.log):
            self.log_area.push(self.progress.log[self._logged])
            self._logged += 1
        if self.progress.message:
            self.status_label.set_text(self.progress.message)
        self.bar.set_value(self.progress.fraction)
        if self.running:
            secs = int(time.monotonic() - self._t0)
            self.elapsed_label.set_text(f"{secs // 60}:{secs % 60:02d}")

    # ------------------------------------------------------------------ #
    # Results rendering
    # ------------------------------------------------------------------ #
    def _render_results(self, result: AnalysisResult) -> None:
        self.results_container.clear()
        with self.results_container:
            if not result.relevant_papers:
                with ui.card().classes("w-full ca-card").style("padding:24px;"):
                    ui.label("No matching papers").style(
                        f"font-weight:700; color:{INK}; font-size:1.05rem;"
                    )
                    ui.label(
                        f"Scanned {result.scanned} papers but found none about "
                        f"“{result.theme}”."
                    ).classes("ca-muted")
                return

            self._render_summary(result)
            self.chart_container = ui.column().classes("w-full").style("gap:0;")
            self._render_controls(result)
            self.topics_container = ui.column().style("width:100%; gap:18px;")
        self._apply_view()

    def _render_summary(self, result: AnalysisResult) -> None:
        with ui.card().classes("w-full ca-card").style("padding:18px 22px;"):
            with ui.row().classes("w-full items-center justify-between").style(
                "flex-wrap:wrap; gap:12px;"
            ):
                with ui.row().style("gap:32px; flex-wrap:wrap;"):
                    self._stat("article", str(result.scanned), "Papers scanned")
                    self._stat(
                        "task_alt", str(len(result.relevant_papers)), f"Relevant to “{result.theme}”"
                    )
                    self._stat("hub", str(len(result.topics)), "Topics")
                    if result.duplicate_groups:
                        self._stat(
                            "content_copy", str(result.duplicate_groups), "Near-duplicate groups"
                        )
                with ui.row().style("gap:8px;"):
                    ui.button(
                        "PPTX", icon="slideshow", on_click=self._download_pptx
                    ).props("unelevated dense no-caps").style("padding:0 12px;")
                    ui.button("JSON", icon="data_object", on_click=self._download_json).props(
                        "outline dense no-caps"
                    ).style("padding:0 10px;").tooltip(
                        "Save this run — reload it later with “Load saved run”."
                    )
                    ui.button("CSV", icon="table_view", on_click=self._download_csv).props(
                        "outline dense no-caps"
                    ).style("padding:0 10px;")
                    ui.button(
                        "BibTeX", icon="format_quote", on_click=self._download_bibtex
                    ).props("outline dense no-caps").style("padding:0 10px;")
            with ui.row().classes("items-center").style("gap:4px; margin-top:4px;"):
                ui.icon("open_in_new").classes("ca-muted").style("font-size:.9rem;")
                ui.link(result.event_url, result.event_url, new_tab=True).classes(
                    "ca-muted"
                ).style("font-size:.8rem;")

    def _stat(self, icon: str, value: str, label: str) -> None:
        with ui.element("div").classes("ca-stat"):
            with ui.element("div").classes("ca-stat-icon"):
                ui.icon(icon).style("font-size:1.4rem;")
            with ui.column().classes("gap-0 items-start"):
                ui.label(value).style(
                    f"font-size:1.6rem; font-weight:700; color:{PRIMARY}; line-height:1.1;"
                )
                ui.label(label).classes("ca-muted").style("font-size:.78rem;")

    def _render_chart(self, names: list[str], counts: list[int]) -> None:
        with ui.card().classes("w-full ca-card").style("padding:18px 22px;"):
            with ui.row().classes("items-center").style("gap:8px;"):
                ui.icon("bar_chart").style(f"color:{PRIMARY}; font-size:1.3rem;")
                ui.label("Papers per topic").style(f"font-weight:700; color:{INK};")
            ui.echart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 8, "right": 24, "top": 16, "bottom": 8, "containLabel": True},
                    "xAxis": {"type": "value", "minInterval": 1},
                    "yAxis": {
                        "type": "category",
                        "data": list(reversed(names)),
                        "axisLabel": {"width": 220, "overflow": "truncate"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "data": [
                                {"value": c, "itemStyle": {"color": TOPIC_COLORS[i % len(TOPIC_COLORS)]}}
                                for i, c in reversed(list(enumerate(counts)))
                            ],
                            "barMaxWidth": 26,
                            "label": {"show": True, "position": "right"},
                        }
                    ],
                }
            ).style(f"height:{max(160, 46 * len(names))}px; width:100%;")

    # ------------------------------------------------------------------ #
    # Results-view controls (all filter/sort live, client-side)
    # ------------------------------------------------------------------ #
    def _render_controls(self, result: AnalysisResult) -> None:
        authors = view.author_choices(result)
        with ui.card().classes("w-full ca-card").style("padding:16px 18px;"):
            with ui.element("div").classes("ca-grid"):
                with ui.element("div").classes("ca-section s12"):
                    ui.icon("filter_alt")
                    ui.label("Explore results")
                    self.filter_status = ui.label("").style(
                        f"text-transform:none; letter-spacing:0; font-weight:600; color:{PRIMARY};"
                        "white-space:nowrap; order:3;"
                    )
                self.search = _icon_slot(
                    ui.input(
                        "Keywords",
                        placeholder="Title or abstract — comma-separated; keywords may contain spaces",
                    )
                    .props("outlined dense clearable")
                    .classes("s8"),
                    "search",
                )
                self.search.on_value_change(lambda _: self._apply_view())
                with ui.element("div").classes("s4").style("display:flex; align-items:center;"):
                    self.global_toggle = ui.switch("Search all topics (one list)").props("dense")
                self.global_toggle.tooltip(
                    "Show every matching paper in one ranked list instead of grouping by topic."
                )
                self.global_toggle.on_value_change(lambda _: self._apply_view())
                self.sort_select = _icon_slot(
                    ui.select(
                        {"confidence": "Confidence", "title": "Title", "year": "Year"},
                        value="confidence",
                        label="Sort by",
                    )
                    .props("outlined dense")
                    .classes("s3"),
                    "sort",
                )
                self.sort_select.on_value_change(lambda _: self._apply_view())
                self.author_select = _icon_slot(
                    ui.select(
                        authors,
                        value=None,
                        label="Filter by author",
                        with_input=True,
                        clearable=True,
                    )
                    .props("outlined dense")
                    .classes("s5"),
                    "person_search",
                )
                self.author_select.on_value_change(lambda _: self._apply_view())
                with ui.element("div").classes("ca-slider s4"):
                    ui.icon("verified").classes("ca-field-icon")
                    ui.label("Min. conf.").classes("ca-muted").style(
                        "font-size:.8rem; white-space:nowrap;"
                    )
                    self.conf_view = ui.slider(
                        min=0, max=1, step=0.05, value=result.min_confidence
                    ).style("flex:1; min-width:60px;")
                    self.conf_view_label = ui.label("").style(
                        f"font-weight:600; color:{PRIMARY}; font-size:.85rem; "
                        "font-variant-numeric:tabular-nums;"
                    )
                    self.conf_view.on_value_change(lambda _: self._apply_view())

    # These delegate to the shared, GUI-agnostic view logic (also used by Gradio).
    @staticmethod
    def _keywords(query: str) -> list[str]:
        return view.keywords(query)

    @staticmethod
    def _matches(paper, keywords: list[str]) -> bool:
        return view.matches(paper, keywords)

    @staticmethod
    def _highlight(text: str, keywords: list[str]) -> str:
        return view.highlight(text, keywords)

    def _sorted(self, papers: list, sort: str) -> list:
        return view.sort_papers(papers, sort)

    def _apply_view(self) -> None:
        """Recompute the filtered/sorted view and re-render chart + papers live."""
        result = self.result
        if result is None or self.topics_container is None:
            return
        query = self.search.value if self.search else ""
        keywords = view.keywords(query)
        min_conf = float(self.conf_view.value) if self.conf_view else 0.0
        author = (self.author_select.value or "") if self.author_select else ""
        sort = (self.sort_select.value or "confidence") if self.sort_select else "confidence"
        is_global = bool(self.global_toggle.value) if self.global_toggle else False

        vd = view.compute_view(
            result, min_conf=min_conf, query=query, author=author, sort=sort
        )

        # Chart reflects the live view.
        if self.chart_container is not None:
            self.chart_container.clear()
            with self.chart_container:
                self._render_chart(vd.names, vd.counts)

        self.topics_container.clear()
        with self.topics_container:
            if is_global:
                shown_papers, shown_topics = self._render_global(vd, keywords)
            else:
                shown_papers, shown_topics = self._render_grouped(vd, keywords)

        self._update_status(result, shown_papers, shown_topics, min_conf, is_global)

    def _update_status(self, result, shown_papers, shown_topics, min_conf, is_global) -> None:
        if self.conf_view_label is not None:
            self.conf_view_label.set_text(f"{min_conf:.2f}")
        if self.filter_status is not None:
            scope = "in one list" if is_global else f"· {shown_topics} of {len(result.topics)} topics"
            self.filter_status.set_text(
                f"{shown_papers} of {len(result.relevant_papers)} papers {scope}"
            )

    def _render_grouped(self, vd, keywords) -> tuple:
        active = bool(keywords)  # auto-open + hide-empty only when keyword filtering
        shown_ids: set[str] = set()  # a multi-topic paper counts once
        shown_topics = 0
        for tv in vd.grouped:
            t = tv.topic
            papers = tv.papers
            shown_ids.update(p.paper_id for p in papers)
            shown_topics += 1
            color = TOPIC_COLORS[t.topic_id % len(TOPIC_COLORS)]
            badge = (
                f"{len(papers)} of {t.count}"
                if len(papers) != t.count
                else f"{t.count} paper{'s' if t.count != 1 else ''}"
            )
            with ui.card().classes("w-full ca-card").style("padding:0; overflow:hidden;"):
                with ui.expansion().classes("w-full").props(
                    "default-opened" if active else ""
                ) as exp:
                    with exp.add_slot("header"):
                        with ui.row().classes("w-full items-center").style("gap:12px;"):
                            ui.element("div").style(
                                f"width:10px; height:10px; border-radius:50%; background:{color};"
                            )
                            ui.label(t.name).style(f"font-weight:700; color:{INK};")
                            ui.label(badge).classes("ca-badge").style(f"background:{color};")
                    with ui.column().classes("w-full").style(
                        "padding:4px 18px 14px 18px; gap:10px;"
                    ):
                        if t.description:
                            ui.label(t.description).style(
                                f"color:{INK}; font-size:.9rem; line-height:1.5;"
                            )
                        if t.findings:
                            with ui.column().classes("w-full").style(
                                f"gap:4px; background:#f8fafc; border:1px solid {LINE}; "
                                "border-radius:8px; padding:12px 16px;"
                            ):
                                with ui.row().classes("items-center").style("gap:6px;"):
                                    ui.icon("auto_awesome").style(f"color:{ACCENT};")
                                    ui.label("Main findings across this topic").style(
                                        f"font-weight:700; color:{PRIMARY}; font-size:.8rem; "
                                        "text-transform:uppercase; letter-spacing:.04em;"
                                    )
                                ui.markdown(
                                    "\n".join(f"- {f}" for f in t.findings)
                                ).style(f"color:{INK}; font-size:.85rem;")
                        ui.label(f"Papers ({len(papers)})").classes("ca-muted").style(
                            "font-size:.8rem; font-weight:600; margin-top:4px;"
                        )
                        for p in papers:
                            self._render_paper(
                                p, keywords,
                                also_in=view.also_in(p, t.topic_id, vd.topic_name),
                                dup_title=view.dup_title(p, vd.all_by_id),
                            )
        if shown_topics == 0:
            ui.label("No papers match the current filters.").classes("ca-muted").style(
                "padding:8px 2px;"
            )
        return len(shown_ids), shown_topics

    def _render_global(self, vd, keywords) -> tuple:
        # Flatten unique papers across topics (a multi-topic paper appears once).
        papers = vd.flat
        with ui.card().classes("w-full ca-card").style("padding:6px 18px 14px 18px;"):
            ui.label(f"All matching papers ({len(papers)})").classes("ca-muted").style(
                "font-size:.8rem; font-weight:600; margin-top:8px;"
            )
            if not papers:
                ui.label("No papers match the current filters.").classes("ca-muted").style(
                    "padding:8px 2px;"
                )
            for p in papers:
                self._render_paper(
                    p, keywords,
                    also_in=[vd.topic_name[tid] for tid in p.topic_ids if tid in vd.topic_name],
                    dup_title=view.dup_title(p, vd.all_by_id),
                    also_label="Topics: ",
                )
        return len(papers), 1 if papers else 0

    def _render_paper(
        self, p, keywords=None, also_in=None, dup_title=None, also_label="Also in: "
    ) -> None:
        keywords = keywords or []
        with ui.column().classes("w-full").style(
            f"gap:3px; padding:10px 0; border-top:1px solid {LINE};"
        ):
            with ui.row().classes("w-full items-start justify-between").style("gap:10px;"):
                if keywords:
                    title_html = self._highlight(p.title, keywords)
                    if p.url:
                        ui.html(
                            f'<a href="{html.escape(p.url)}" target="_blank" '
                            f'rel="noopener" class="ca-title">{title_html}</a>'
                        )
                    else:
                        ui.html(f'<span style="color:{INK};font-weight:600;">{title_html}</span>')
                elif p.url:
                    ui.link(p.title, p.url, new_tab=True).classes("ca-title")
                else:
                    ui.label(p.title).style(f"color:{INK}; font-weight:600;")
                with ui.row().style("gap:6px; flex-wrap:nowrap;"):
                    if dup_title:
                        with ui.element("span").classes("ca-badge").style(
                            "background:#b7791f;"
                        ) as dup:
                            ui.icon("content_copy")
                            ui.label("near-dup")
                        dup.tooltip(f"Near-duplicate of: {dup_title}")
                    if p.confidence is not None:
                        with ui.element("span").classes("ca-badge").style(
                            f"background:{MUTED};"
                        ) as conf:
                            ui.icon("verified")
                            ui.label(f"{p.confidence:.0%}")
                        conf.tooltip("Relevance confidence")
                    if p.pdf_url:
                        with ui.link(target=p.pdf_url, new_tab=True).classes("ca-badge"):
                            ui.icon("picture_as_pdf")
                            ui.label("PDF")
            if p.authors:
                authors = ", ".join(p.authors[:6]) + ("…" if len(p.authors) > 6 else "")
                with ui.row().classes("items-center no-wrap").style("gap:4px;"):
                    ui.icon("group").classes("ca-muted").style("font-size:.95rem;")
                    ui.label(authors).classes("ca-muted").style("font-size:.8rem;")
            if also_in:
                ui.label(also_label + ", ".join(also_in)).classes("ca-muted").style(
                    "font-size:.78rem;"
                )
            if p.abstract:
                with ui.expansion("Abstract").classes("w-full").props(
                    'dense header-class="ca-abstract-head"'
                ):
                    if keywords:
                        ui.html(self._highlight(p.abstract, keywords)).style(
                            f"color:{INK}; font-size:.85rem; line-height:1.5;"
                        )
                    else:
                        ui.label(p.abstract).style(
                            f"color:{INK}; font-size:.85rem; line-height:1.5;"
                        )
            if p.reason:
                with ui.element("div").classes("ca-hint"):
                    ui.icon("lightbulb").style("color:#b7791f;")
                    ui.label(p.reason).style("font-style:italic;")

    # ------------------------------------------------------------------ #
    # Exports
    # ------------------------------------------------------------------ #
    async def _download_pptx(self) -> None:
        if not self.result:
            return
        from .pptx_export import build_pptx

        ui.notify("Building slide deck…", type="ongoing")
        try:
            data = await asyncio.to_thread(build_pptx, self.result)
        except Exception as e:  # missing dependency or rendering failure
            ui.notify(str(e), type="negative", multi_line=True)
            return
        ui.download.content(
            data,
            "analysis.pptx",
            media_type=(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            ),
        )

    def _download_json(self) -> None:
        if not self.result:
            return
        ui.download.content(view.json_bytes(self.result), "analysis.json")

    def _download_bibtex(self) -> None:
        if not self.result:
            return
        from .bibtex import build_bibtex

        ui.download.content(
            build_bibtex(self.result).encode("utf-8"),
            "papers.bib",
            media_type="application/x-bibtex",
        )

    def _download_csv(self) -> None:
        if not self.result:
            return
        ui.download.content(view.csv_bytes(self.result), "analysis.csv")


def create_ui() -> None:
    AnalyzerUI().build()
