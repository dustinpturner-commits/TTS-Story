# Gemini TTS: Hosted Voices and Direction

Gemini TTS generates speech through Google's API. It is separate from the Gemini LLM provider used by Prep text: configure the **TTS API key** even if the LLM already works. TTS-Story offers Flash and Flash-Lite narration choices, subject to your account's model access and quota. Requests can be billable.

## Set up and assign voices

1. Open **Settings → Engines → Gemini TTS** and enter the dedicated TTS API key. Use **Test connection & load models and voices** to check model access and list presets and hosted voices without generating audio, then save the provider.
2. Load the voice catalog and test the connection.
3. Choose a Gemini narration engine on the Generate page before assigning voices.
4. Open each speaker in the Cast list and select a Google preset or saved custom voice. Play its preview when available.
5. Save the project and generate a short passage before a full book.

![Edit speaker drawer showing voice assignment and design controls](../../../static/help/screenshots/voice-assignments.png)

*The shared Edit speaker drawer is where each character's voice is assigned; available voices depend on the selected engine.*

A local recording from the reference sample library is not interchangeable with a Google hosted custom voice. Use compatible voices shown for the selected engine; switching to a local cloning engine does not make a hosted voice ID into a local sample.

## Design and audition

Build or edit the speaker's Voice type and Voice design prompt, select **Gemini TTS** as the design engine, and generate candidates. Google supplies the audition wording for these designs; the local Preview text field does not control that hosted design preview. Select a candidate after listening, or discard the pending audition before making replacements. Pending candidates are saved for review rather than silently lost when the drawer closes.

For a whole cast, use **Generate voices** beside **Build profiles**. The Gemini design-model selector appears only when Gemini is selected as the design engine. Speakers marked **Ready** are skipped by default; an explicit **Include ready speakers** option is available. Pending auditions are retained without another generation request. Review cloud billing confirmations before proceeding.

## Hosted voice management and billing

Use **Available Voices → Gemini Custom Voices · Cloud** to search saved designs by name or ID, play their previews, and select several for deletion. Presets cannot be deleted. Removing a hosted voice leaves existing rendered audio unchanged, but projects that reference its ID need a replacement before future synthesis or regeneration.

Selecting an audition candidate offers to remove only the unselected candidates recorded in that audition. Cancelling keeps them. Closing without a selection preserves pending candidates; save the project for use in another browser. To replace an unwanted pending audition, choose **Generate Voice** again and confirm removal before billable replacement requests begin. Previously assigned voices from other auditions are not removed by this cleanup.

Up to four candidates per speaker are requested concurrently, subject to account quotas. Bulk casting processes speakers sequentially with pause/resume checkpoints and keeps successful candidates after partial failures. Retained pending auditions do not issue new design requests. Keep the page open while requests run and save after making selections. **Quick test** and regeneration are synthesis requests and may be billable; playing an already saved preview does not create a new voice.

A designed Google voice requires a Gemini narration engine. If another engine is selected, **Use voice** offers to switch the project's engine first; that affects all speakers, so review their assignments. Hosted IDs have provider-managed limits and expiry: consult [Google's Voice Design guide](https://ai.google.dev/gemini-api/docs/voice-design) before planning a large cast. Also review [current pricing](https://ai.google.dev/gemini-api/docs/pricing) and [API terms and data handling](https://ai.google.dev/gemini-api/terms) before submitting client manuscripts. A separate TTS key is not a separate Google billing project.

## Directed narration and repair

Bulk **Generate voices** assigns a single successful candidate directly to its speaker when Gemini narration is selected. Multiple candidates stay pending for you to choose. Existing unselected single auditions can be recovered through **Auto assign** without generating again; Auto assign only proposes custom Google voices and never substitutes a preset for a missing match.

Use the directed Strict Book Conversion prompts to keep delivery guidance in `[direction]...[/direction]` blocks rather than spoken text. Choose an appropriate stable Voice type for each speaker and restrained delivery guidance for narration. Review a short generated passage; extreme instructions can change the character of the delivery.

In Library → Review chunks, inspect the engine, voice, spoken text and Voice direction before regenerating. Regeneration makes a new synthesis request and can incur charges; playing a saved preview does not create a new voice.

## Small quotas: fewer requests and automatic pausing

Google limits Gemini TTS by requests per minute (RPM) and requests per day (RPD) for each project and model, and new paid projects can have very small TTS allowances. Your project's actual numbers are on the **Rate limit** page in Google AI Studio. Each request counts once, whatever its length, so a book tagged into many short passages can use up a daily allowance after only a chapter or two.

### One click: Optimize for my Google usage tier

Pick your tier (Free, Tier 1 or Tier 2 or higher; AI Studio → Rate limit shows it) and click **Optimize & save**. It saves these settings at once:

| Setting | Free | Tier 1 | Tier 2+ |
|---|---|---|---|
| Merge consecutive passages | On | On | On |
| Target chunk size | 1,400 characters | 1,400 | 1,400 |
| Requests per minute | 3 | 9 | No limit |
| Requests per day | 10 | 100 | No limit |
| Learn limits from Google | On | On | On |
| Parallel requests | 1 | 2 | 4 |
| Reuse earlier takes | 2,048 MB | 2,048 MB | 2,048 MB |
| LLM tagging chunk size | 1,500 words | 1,500 words | 1,500 words |
| Natural pauses and even loudness (all engines) | On | On | On |

The limits are Google's published numbers for the 3.8 TTS models as of December 2026. If your project shows different numbers, adjust them or rely on **Learn limits from Google**. The tagging chunk size matters because the tagging instructions are sent again with every chunk: larger chunks send them less often. The settings apply to jobs created afterwards. You can still change any of them by hand.

On the free tier, Google may use what you send to improve its products, and people may review it.

### The individual settings

Under **Settings → Engines → Gemini TTS → Quota & request budget**:

- **Merge consecutive passages by the same speaker** joins neighbouring passages that share a speaker and direction, up to **Target chunk size**, so each request carries more text. Passages with different directions, other speakers and pause markers are never joined. Directed scripts usually give each passage its own direction, so merging saves the most on undirected scripts and on runs of narration that share a direction. The setting is saved with each job, so it applies to jobs created after you change it.
- **Requests per minute** paces requests so parallel requests and concurrent jobs stay under your RPM. Set it just under the limit shown in AI Studio.
- **Requests per day** stops sending once the day's count is reached. Counts are kept per key and model, survive restarts, and reset at midnight Pacific time.

With a per-minute or per-day limit set, or **Learn limits from Google** on, TTS-Story works in quota-aware mode. When the daily limit is reached, or Google reports that the daily quota is used up, the job pauses instead of failing. Finished chunks are kept, the queue shows when it will resume, and it resumes automatically after the reset while TTS-Story is running (including after a restart). **Resume** tries earlier, but the job pauses again without sending anything while that key and model are still marked as used up for the day. **Cancel** stops it. A per-minute rate limit from Google is waited out (several times if needed) after the delay it suggests; refused requests don't count against your daily limit. Raising **Requests per day** takes effect immediately, but a quota that Google itself reported as used up stays paused until the reset.

**Learn limits from Google** uses a smaller quota that Google reports in a rate-limit response for the rest of that day, so a wrong or outdated setting costs at most one refused request.

Leave both limits at 0 and **Learn limits from Google** off to keep the previous behaviour: no local pacing, rate limits retried briefly and then reported as an error, and server errors not retried.

**Reuse earlier takes** keeps generated Gemini audio on this computer, up to the size you set, and reuses a take when the same text is rendered again with the same model, voice and direction. Re-running a chapter, or re-tagging part of it, then sends requests only for passages that changed. Speed and pitch are applied after the cache, so changing them still reuses the take. **Regenerate** in review always asks Google for a new take and stores that one instead. Audio takes about 3 MB per minute; the oldest unused takes are removed first. Set 0 to turn it off.

In quota-aware mode, Google server errors that are usually temporary (500, 502, 503, 504 and request timeouts) are retried with a short wait. If they keep failing, or the connection fails, or Google keeps refusing with per-minute rate limits, the job pauses instead of failing and retries automatically after 5 minutes, then 15 minutes, 30 minutes, 1 hour and 2 hours (repeating every 2 hours). Any finished chunk resets the sequence. Errors that waiting won't fix, such as an invalid key or a rejected request, still fail the job. A connection failure may already have been billed, so its chunk can be paid for twice.

The queue shows each job's provider requests, tokens reported by Google and chunks reused from the cache.

Longer requests mean fewer of them, but very long single requests have been reported to change voice partway through. Keep **Target chunk size** moderate (around 1,000–1,500 characters) and listen to a sample chapter.

## Troubleshooting

- **404 or unsupported engine after updating:** restart your own backend and reload the browser. Check that an older backend is not still serving the page.
- **Quota, authentication or model-access errors:** verify the TTS key, account access and billing separately from the Prep text LLM key.
- **A hosted audition fails:** inspect the provider error shown in the dialog. Keep successful pending candidates and retry deliberately; creating voices can be billable.
- **No preview for an existing selection:** not all preset/catalog entries include a stored preview. Use a short Quick test when needed, with awareness of possible synthesis charges.

See [Generate and Auto-Assign Voices](help:auto-assign-voices) and [Cloud Errors](help:cloud-errors).
