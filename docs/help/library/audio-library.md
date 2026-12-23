# Use the Audio Library

Completed generation jobs are collected in [Audio Library](app:library). Library is the working area for listening, downloading, correcting chunks, and rebuilding final audio. It is also where review takes place; the review panel opens inline under the chapter you are reviewing.

![Library productions with one expanded into chapter rows and the More actions menu open on another](../../../static/help/screenshots/audio-library.png)

*Expand a production to reach its chapter rows; Download, Edit metadata, Rebuild, and the … menu hold the remaining actions.*

## Read a production row

Each row shows a play button, the title, a line with engine, format, size and date, the duration, **Download ▾**, **Edit metadata**, **Rebuild**, a **…** (More actions) menu, and a chevron that shows the chapters.

The actions are:

- **Download ▾:** **Full story** (or **Audio file**), **All chapters** (ZIP), and **Audiobook** (M4B) for chapter-mode items.
- **Edit metadata:** Set title, author, genre, year, and description.
- **Rebuild:** Recompile outputs from the saved chunk audio.
- **… menu:** **Rename title**, **Review all chunks**, **Alt words** (pronunciation replacements for future regeneration of this item), **Metrics** (when the job has timing metrics), **Time codes** (chapter start times for a video description), **About these actions**, and **Delete** (permanently removes the item and its generated files).

Choose **Rename title** in the **…** menu to edit the Library title. This changes the saved Library metadata; it does not alter the source manuscript.

## Play the result

Use the round play button; while it plays, the expanded row shows a seek bar and a stop button. Only one Library player is active at a time.

For chapter-mode items, click the chevron to list the chapters. Each chapter row has **Review chunks**, a play button, a download icon, and a **…** menu with **Rename chapter** and **Download chapter**. The **Full story** row offers **Review chunks** and a download icon when a combined file exists.

## Review and correct audio

Click **Review chunks** on a chapter or Full story row (or **… → Review all chunks**). TTS-Story loads the saved chunks into a review panel under that row, where you can edit text, change voices or engines, apply FX, and regenerate selected audio.

After regeneration, rebuild the affected chapter or all outputs. A previously compiled chapter does not update merely because one of its source chunks changed. Follow [Review and Regenerate Chunks](help:job-review).

## Quality pass, preview and build speed

At the top of chunk review:

- **Check pronunciation** transcribes every passage on this computer and marks those whose words differ from the script with **Check words**.
- **Start automatic quality pass** checks pronunciation and then opens **Review flagged**. Nothing is regenerated until you decide.
- **Recently regenerated** (at the top of Review flagged) lists every passage regenerated in the book, newest first, whether or not it is still flagged: a player for the new take, when it was regenerated, what the re-check found and heard, the previous take to compare, and **Regenerate again**. Every finished passage in the progress box has **▶ Listen**, which opens and plays it there.
- **Review flagged** lists each flagged passage by its ID (for example `#2-133`: chapter 2, passage 133) with the passage before and after for context. The words that differ are highlighted in the script and in what was heard. Flags are grouped:
  - **Most likely real mistakes** are ticked for redo.
  - **Could go either way** are not ticked.
  - **Probably the checker, not the voice** (numbers written as digits, sound-alike words, spellings) are collapsed.
- For each passage you can:
  - play it, or **Play in order** to hear them all. The label next to the chapter says when the take you hear was made ("New take from 8:57 PM" after a redo). After a redo, **Before redo** plays the take it replaced, with what the checker heard in it, so you can compare (the replaced take is kept in the book's `previous_takes` folder, one per passage);
  - click **Sounds right** to move it to **Marked as sounding right** (cleared again if the passage gets a new take);
  - **Accept “kress” for “cress” in this book** when only the checker spells a name differently;
  - **Edit passage…** to open the passage's whole text and change any words in it (every flagged word at once; the first flagged word is selected). Tick **Also correct the script text** for a typo or missing apostrophe (the book's text is changed); leave it unticked to change only what the voice is asked to say, such as a respelled name ("Core-vane"). **Regenerate now** (or Ctrl+Enter) redoes just that passage at once and reopens it, playing the new take, when it is ready; **Save for later** ticks it to go with the others. Plain regeneration of the same text can fix an occasional slip, but a voice that keeps misreading a word usually needs the word changed first.
  - **Don't check "Cress"** to add a word to **Words not to check** (Settings → Audio & generation). The check never flags those script words again, in any book, and passages already checked are cleared at once. Edit or remove words in Settings.
- **Regenerate only the N ticked passages** lists the passage IDs and asks before it starts (with a cloud voice, one request each; at most 50 at a time). Only those passages are regenerated: they are checked again and the book is rebuilt. Ticks and **Say it as…** words are saved as you click, so they are still there after you close the review or restart TTS-Story; a passage's choices reset when it gets a new take.
- While it runs, a box at the top of Chunk review shows each passage as waiting, generating, done or failed, then whether it now matches the script or is still flagged. The same list is in **Queue → Passage redos**, for every book, along with passages regenerated with a passage's own Regenerate button. Finished redos stay there (the latest 1,000, kept in `data/passage_redo_history.json`) until you clear a book's history; **Open in Library** and **▶ Listen** take you back to the book or the still-flagged passage.
- Redos are paced against the same Gemini limits as jobs and share the same daily count. If the daily allowance runs out, the remaining passages pause and continue after the reset; if the service is failing for now, they wait 5 min, 15 min, 30 min, 1 h, then 2 h between tries. TTS-Story has to stay running for a paused redo to continue; after a restart, your ticks are still saved, so start it again from Review flagged.
- **Preview first minute** builds about a minute of the first chapter with the book's current pause, loudness and speed settings, so you can hear a change before rebuilding.

Each speaker's panel has **Speed when the book is built**: speeds that speaker up or down when chapters are built, without changing pitch and without regenerating. It is saved for this book only. If the voice was generated at a speed other than 1, **Undo voice speed** sets the value that cancels it.

To rebuild several books at once, tick them in the Library list and choose **Rebuild selected**. They are rebuilt with the current settings for natural pauses, loudness, silence, format and speed changes (a book's own speaker speeds are kept). No audio is regenerated.

The pronunciation check needs a one-time install: **Settings → Audio & generation → Pronunciation check → Install**.

## Use Library-specific alternate words

The Generate-page Alternate Word Registry is temporary unless saved in a Project, but a Library item's **… → Alt words** list is stored with that item. Edit it before regenerating a recurring mispronunciation.

Replacements are case-insensitive literal substrings and run in list order. They are not whole-word rules. Test a narrow replacement before applying it across a speaker or book. See [Alternate Word Registry](help:alt-word-registry).

## Refresh and delete safely

Use **Refresh** after an export or rebuild if the row has not updated yet.

The first Library visit after updating builds a local index from your existing productions; large libraries may take longer once. Later visits can show the saved listing while TTS-Story checks for changes. When the Library is open it checks periodically; **Refresh** starts a check immediately. Missing audio is flagged, not automatically deleted. The index is a rebuildable cache, not a replacement for your audio or production metadata.

Deleting a Library item removes its audio directory, chunk data, metadata, and job log. This is different from removing a Queue record, which preserves completed audio. **Clear all** permanently deletes every Library item; download or back up anything you need first.

For storage locations and backup boundaries, see [Local Data, API Keys, and Backups](help:data-storage).
