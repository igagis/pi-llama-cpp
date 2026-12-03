import {
  type BeforeProviderRequestEvent,
  type ExtensionAPI,
  type ExtensionContext,
  type ProviderStreamEvent,
} from "@earendil-works/pi-coding-agent";
import type { CompletionTracker } from "./completionTracker";
import { PROVIDER_NAME, READABLE_TIMEOUT } from "../constants";
import {
  sessionSwitchWarning,
  errorMessage,
  unloadingModel,
  unloadedModel,
  loadingModelPolling,
  loadingModelProgress,
  modelReady,
} from "../ui/notifyMessages";

import { Status } from "../enums/status";
import { ModelSelectEvent } from "../interfaces/events";
import type { SettingsService } from "../settings/settings";
import { Model } from "../models/model";
import { ServerManager } from "./server";
import { InflightTracker } from "./inflightTracker";
import { SSEClient } from "../sse/client";

export class EventManager {
  /**
   * Bumped on every session_start/session_shutdown so async work can detect
   * that the session it was started in has been replaced. Pi passes fresh
   * ctx/pi to handlers, but async work that crosses a session replacement
   * must not use the (now stale) objects — those throw. Plain data (this
   * generation counter) is session-safe.
   */
  private sessionGeneration = 0;
  private sessionActive = true;

  constructor(
    private readonly serverManager: ServerManager,
    private readonly settings: SettingsService,
    public readonly inflightTracker: InflightTracker,
    private readonly completionTracker: CompletionTracker,
  ) {}

  /** Marks the start of a fresh session. Called on session_start. */
  onSessionStart(): void {
    this.sessionGeneration++;
    this.sessionActive = true;
  }

  /**
   * Returns true when the captured generation is still the live session.
   * Captured once at the start of async work; reused after any await.
   *
   * @param generation — generation captured at work start
   */
  private isCurrentSession(generation: number): boolean {
    return this.sessionActive && generation === this.sessionGeneration;
  }

  /**
   * Reacts to a new model event triggered by Pi
   *
   * @param event Model selection event
   * @param ctx Pi context
   * @param pi Pi extension API
   */
  async onModelSelect(
    event: ModelSelectEvent,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ) {
    // Check if the model_select event should be used
    if (!(await this.settings.resolveReactToModelSelect())) return;

    for (const { providerId, models } of this.serverManager.servers) {
      if (event.model.provider !== providerId) continue;

      const model = models.find((m) => m.id === event.model.id);
      if (!model) continue;

      await this.loadWithFeedback(model, ctx, pi);
      return;
    }
  }

  /**
   * Loads the model if auto-loading is enabled and the model is unloaded,
   * or waits for an in-flight load if the model is already loading.
   *
   * @param model The model to potentially auto-load
   * @param ctx Pi context
   * @param pi Pi extension API
   */
  private async autoLoadIfNeeded(
    model: Model,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ): Promise<void> {
    if (!(await this.settings.resolveAutoloadOnMessage())) return;

    const status = await model.getStatus();

    // UNLOADED: need to load it.
    // LOADING: wait for an external load (our own load() is idempotent).
    if (status === Status.UNLOADED || status === Status.LOADING) {
      return await this.loadWithFeedback(model, ctx, pi);
    }
  }

  /**
   * Unloads a model: shows status notifications and re-scans providers.
   *
   * Fire-and-forget — the caller does not need to await this method.
   *
   * @param model The model to unload
   * @param ctx Pi context
   * @param pi Pi extension API (for provider re-scan)
   */
  async unloadModel(
    model: Model,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ): Promise<void> {
    // Session-safe guard: the await below can cross a session replacement,
    // after which ctx/pi are stale and throw.
    const generation = this.sessionGeneration;
    const isCurrent = () => this.isCurrentSession(generation);

    ctx.ui.notify(unloadingModel(model.name), "info");

    try {
      await model.unload();
      if (isCurrent()) ctx.ui.notify(unloadedModel(model.name), "info");
    } catch (err) {
      if (isCurrent()) ctx.ui.notify(errorMessage(err), "error");
    } finally {
      // Re-scan providers so the model registry reflects the new state
      if (isCurrent()) {
        try {
          await this.serverManager.update(pi);
        } catch {
          // Session went stale between the guard and this await — ignore.
        }
      }
    }
  }

  /**
   * Disconnects all SSE clients on session shutdown.
   * Covers orphaned clients from re-scans that the ServerManager
   * no longer tracks.
   */
  onSessionShutdown(): void {
    this.sessionGeneration++;
    this.sessionActive = false;
    SSEClient.disconnectAll();
  }

  /**
   * Session-switch handler. Registered once at extension init.
   * Only notifies if a model load is actually in-flight.
   *
   * @param ctx Pi context
   */
  async onSessionBeforeSwitch(ctx: ExtensionContext) {
    if (
      !this.inflightTracker.inflightModel &&
      this.inflightTracker.inflightModels.size === 0
    )
      return;

    const name = this.inflightTracker.inflightModel?.name;
    ctx.ui.notify(
      name
        ? sessionSwitchWarning(name)
        : sessionSwitchWarning("<batch reload>"),
      "warning",
    );

    // Show the notification for a reasonable amount of time
    await new Promise((r) => setTimeout(r, READABLE_TIMEOUT));
  }

  /**
   * Intercepts the request to add extra information, useful to llama.cpp.
   * Adds a custom thinking budget to the request payload.
   *
   * @param event Request event
   * @param ctx Pi context
   * @param pi Pi extension API
   * @returns Updated payload
   */
  async onBeforeProviderRequest(
    event: BeforeProviderRequestEvent,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ) {
    const payload = event.payload as { model?: string };
    const { model } = payload;
    if (!model) return payload;

    // Check if this model belongs to one of our servers
    const serverModel = this.serverManager.servers
      .flatMap((s) => s.models)
      .find((m) => m.id === model);

    if (!serverModel) return payload;

    // Session-safe guard: the auto-load await below can cross a session
    // replacement; ctx/pi are stale afterwards and throw.
    const generation = this.sessionGeneration;

    // Auto-load if enabled and model is unloaded
    await this.autoLoadIfNeeded(serverModel, ctx, pi);

    if (!this.isCurrentSession(generation)) return payload;

    // Retrieve pi's current thinking level, so we can setup a budget
    const level =
      ctx.thinkingLevel ?? this.settings.resolveThinkingLevel() ?? "medium";
    const budgets = this.settings.resolveThinkingBudgets();
    const thinking_budget_tokens = budgets[level];

    // llama.cpp uses the same effort names as Pi (minimal, low, medium, high, xhigh, max).
    const reasoning_effort = level;

    // Setup payload
    // Non-reasoning model — no reasoning at all.
    if (level === "off" || !serverModel.reasoning)
      return { ...payload, chat_template_kwargs: { enable_thinking: false } };

    // Reasoning model: arm the budget sampler so /models rush can
    // force-end reasoning mid-stream at any level.
    const reasoning_control = true;

    return {
      ...payload,
      thinking_budget_tokens,
      reasoning_control,
      reasoning_effort,
    };
  }

  /**
   * Reloads a model: unloads it first, then loads with full feedback.
   *
   * Non-blocking internally (fire-and-forget). Callers may `await` the
   * returned promise if they need to block until the load completes.
   *
   * @param model The model to reload
   * @param ctx Pi context
   * @param pi Pi extension API (for model switching and provider re-scan)
   */
  async reloadModel(
    model: Model,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ): Promise<void> {
    // Session-safe guard: the await below can cross a session replacement,
    // after which ctx/pi are stale and throw.
    const generation = this.sessionGeneration;
    const isCurrent = () => this.isCurrentSession(generation);

    ctx.ui.notify(unloadingModel(model.name), "info");

    try {
      await model.unload();
      if (!isCurrent()) return;
      ctx.ui.notify(unloadedModel(model.name), "info");
    } catch (err) {
      if (isCurrent()) ctx.ui.notify(errorMessage(err), "error");
      return;
    }

    await this.loadWithFeedback(model, ctx, pi);
  }

  /**
   * Loads a model with full feedback: loading notification, SSE progress
   * (when available), inflight tracking, ready/error notifications,
   * model switch, provider re-scan, and status bar refresh.
   *
   * Non-blocking internally (fire-and-forget). Callers may `await` the
   * returned promise if they need to block until the load completes.
   *
   * @param model The model to load
   * @param ctx Pi context
   * @param pi Pi extension API (for model switching and provider re-scan)
   */
  async loadWithFeedback(
    model: Model,
    ctx: ExtensionContext,
    pi: ExtensionAPI,
  ): Promise<void> {
    // Capture the session generation up front. All work below may cross a
    // session replacement (resume/reload/new session); the captured ctx/pi
    // become stale afterwards and throw, so every session-bound step is
    // gated on this generation.
    const generation = this.sessionGeneration;
    const isCurrent = () => this.isCurrentSession(generation);

    this.inflightTracker.inflightModel = model;
    this.inflightTracker.inflightModels.add(model);

    let cleanupProgress = () => {};
    let heartbeat: ReturnType<typeof setInterval> | null = null;

    try {
      const server = this.serverManager.getServer(model);
      const hasSSE = server?.sseManager && (await server.sseManager.probeSSE());

      if (!isCurrent()) return; // session replaced while probing

      if (hasSSE) {
        // Initial notification + SSE progress events
        ctx.ui.notify(loadingModelPolling(model.name, 0), "info");
        cleanupProgress = server.sseManager.subscribeToProgress(
          model.id,
          (percentage, stage) => {
            if (!isCurrent()) return;
            ctx.ui.notify(
              loadingModelProgress(model.name, percentage, stage),
              "info",
            );
          },
        );
      } else {
        // Fallback: periodic elapsed-time updates when SSE progress is unavailable
        const startedAt = Date.now();
        const interval = await this.settings.resolvePollingInterval();

        if (!isCurrent()) return;

        ctx.ui.notify(loadingModelPolling(model.name, 0), "info");
        heartbeat = setInterval(() => {
          if (!isCurrent()) {
            clearInterval(heartbeat ?? 0);
            return;
          }
          const seconds = Math.round((Date.now() - startedAt) / 1000);
          ctx.ui.notify(loadingModelPolling(model.name, seconds), "info");
        }, interval);
      }

      // Execute the loading process
      const loadPromise = (async () => {
        await model.load();

        if (!isCurrent()) return; // session replaced during load

        ctx.ui.notify(modelReady(model.name), "info");

        // Switch the loaded model in Pi's registry
        const { serverId } = model;
        const piModel = ctx.modelRegistry.find(serverId, model.id);
        if (piModel) await pi.setModel(piModel);
      })();

      this.inflightTracker.inflightPromise = loadPromise;

      try {
        await loadPromise;
      } catch (err) {
        if (isCurrent()) ctx.ui.notify(errorMessage(err), "error");
      }
    } finally {
      clearInterval(heartbeat ?? 0);
      cleanupProgress();
      this.inflightTracker.inflightModels.delete(model);
      this.inflightTracker.reset();
      this.inflightTracker.inflightPromise = null;

      // Re-scan providers so the model registry reflects the new state.
      // Skipped entirely when the session was replaced mid-load — the
      // replacement session re-registers providers via its own startup.
      if (isCurrent()) {
        try {
          await this.serverManager.update(pi);
          ctx.ui.setStatus(PROVIDER_NAME, " ");
          ctx.ui.setStatus(PROVIDER_NAME, undefined);
        } catch {
          // Session went stale between the guard and this await — ignore.
        }
      }
    }
  }

  /**
   * Captures the latest completion ID from streaming chat responses.
   *
   * Only tracks completions from our own providers.
   */
  onProviderStreamEvent(event: ProviderStreamEvent): void {
    // Only track our own provider's completions — find in one pass
    const server = this.serverManager.servers.find(
      (s) => s.providerId === event.provider,
    );
    if (!server) return;

    // Chat completion chunks have an `id` field
    const data = event.data as { id?: string } | undefined;
    if (!data?.id) return;

    this.completionTracker.set({
      modelId: event.model,
      serverUrl: server.baseUrl,
      completionId: data.id,
      providerId: server.providerId,
    });
  }

  /**
   * Clears the tracked completion ID when the agent finishes.
   */
  onMessageEnd(): void {
    this.completionTracker.reset();
  }
}
