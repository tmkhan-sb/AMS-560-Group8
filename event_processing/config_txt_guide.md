# `config.txt` Configuration Guide

This guide explains what each setting in `config.txt` controls for the **Event Stream Generator** in plain, simple language.

---

## 1. Database File Paths

* **`messages_input_path`**
  * **What it does:** Tells the generator where to find the CSV file containing the raw messages (tweets, news posts, feeds) that will be streamed out.
  * **Example:** `"../database/messages_input.csv"`

* **`messages_ground_truth_path`**
  * **What it does:** Tells the generator where to find the CSV file with the "answer key" (ground truth). This file is used to know which messages are real, which ones have errors, and what the true event details are.
  * **Example:** `"../database/messages_ground_truth.csv"`

---

## 2. Event Selection & Filtering

* **`time_period`**
  * **What it does:** Sets the start and end time window for the simulation. Only messages/events falling within this window are selected.
  * **`start`**: When the window begins (e.g., `"2026-09-12 10:00"`).
  * **`end`**: When the window ends (e.g., `"2026-09-12 12:00"`).

* **`num_events`**
  * **What it does:** Controls how many real events the generator picks from the database for the simulation.
  * **Example:** Set to `1` to focus on a single event, or `15` to simulate 15 events happening together.

* **`max_messages`** *(Optional)*
  * **What it does:** Caps the total number of messages pulled from the database for your selected event(s).
  * **Example:** Setting `"max_messages": 300` with `"num_events": 1` pulls a 300-message subset for that single event (mixing clean messages and errors). If omitted or set to `null`, all matching messages are loaded.

* **`event_types`**
  * **What it does:** Sets which types of events to pick and their percentage mix.
  * **Example:**
    ```json
    "event_types": {
      "concert": 40.0,
      "sports": 25.0,
      "festival": 20.0,
      "conference": 15.0
    }
    ```
    This means 40% concerts, 25% sports, 20% festivals, and 15% conferences. If you only want concerts, set `"concert": 100.0`.

* **`places`**
  * **What it does:** Filters events by location (such as a venue name like `"Madison Square Garden"`, a neighborhood, a TLC zone ID number, or `"everywhere"` for all locations).
  * **Note:** If you enter a location that does not exist in the database, the generator automatically ignores it so your run won't break with zero events.

* **`source_types`**
  * **What it does:** Chooses which message channels are allowed in the stream.
  * **Valid options:** `"News"`, `"Social Media"`, `"Event Feeds"`, `"Official Feeds"`.

---

## 3. Speed & Runtime Controls

* **`messages_per_minute`** & **`output_rate`**
  * **What they do:** Control how fast messages are emitted during a real-time simulation (in messages per minute). Keep both set to the same positive number (e.g., `1.0` = 1 message per minute, `60.0` = 1 message per second).

* **`runtime_limit`**
  * **What it does:** Sets the maximum time (in seconds) the generator is allowed to run before stopping automatically.
  * **Example:** `3600.0` equals 1 hour.

---

## 4. Errors & Noise Mix (`error_distribution`)

Controls the percentage of bad, noisy, or fake messages mixed into the stream alongside truthful messages. Whatever percentage is left over (up to 100%) will be clean, accurate messages.

### Value Errors (`value_errors`)
* **`single_wrong`**: Percentage of messages where **one** detail (like the end time) is wrong.
* **`multiple_wrong`**: Percentage of messages where **several** details (location, end time, crowd size) are wrong.
* **`stale`**: Percentage of messages reporting outdated information (such as an old end time).
* **`contradictory`**: Percentage of messages that directly conflict with other reports (e.g., wrong crowd size).

### Field & Metadata Errors (`field_metadata_errors`)
* **`missing_data`**: Percentage of messages that leave out key details (like missing location or start/end time).
* **`wrong_data`**: Percentage of messages with corrupted start times or attendance numbers.

### Adversarial Errors (`adversarial_errors`)
* **`spam`**: Percentage of junk, off-topic, or promotional messages.
* **`prompt_injection`**: Percentage of messages containing hidden text trying to trick an AI parser.
* **`malicious_bot_bursts`**: Percentage of coordinated fake messages sent by bots to distort location, time, or crowd size.

---

## 5. System & Debugging Settings

* **`llm_usage_scale`**
  * **What it does:** Controls how much an AI language model (LLM) is used (`0.0` = off / 0%, `1.0` = full / 100%). Set to `0.0` when pulling pre-written messages directly from the CSV database.

* **`debug`**
  * **What it does:** When `true`, attaches ground-truth labels and error details inside each generated message's `debug` field and logs run details to `generator_debug.db` so you can check accuracy. Set to `false` to hide answer-key metadata from the stream.

* **`seed`**
  * **What it does:** A random number seed (e.g., `42`). Using the same seed ensures the generator picks the exact same events and messages every time you run it, making tests repeatable.

---

## Quick Example: 300 Messages of 1 Concert

If you want to test **300 data points of a single concert** with realistic noise:

```json
{
  "messages_input_path": "../database/messages_input.csv",
  "messages_ground_truth_path": "../database/messages_ground_truth.csv",
  "time_period": {
    "start": "2026-09-12 10:00",
    "end": "2026-09-12 12:00"
  },
  "num_events": 1,
  "max_messages": 300,
  "event_types": {
    "concert": 100.0
  },
  "places": "Madison Square Garden",
  "source_types": ["News", "Social Media", "Event Feeds", "Official Feeds"],
  "output_rate": 1.0,
  "messages_per_minute": 1.0,
  "error_distribution": {
    "value_errors": { "single_wrong": 5.0, "multiple_wrong": 3.0, "stale": 4.0, "contradictory": 3.0 },
    "field_metadata_errors": { "missing_data": 3.0, "wrong_data": 4.0 },
    "adversarial_errors": { "spam": 2.0, "prompt_injection": 1.5, "malicious_bot_bursts": 1.5 }
  },
  "runtime_limit": 3600.0,
  "llm_usage_scale": 0.0,
  "debug": true,
  "seed": 42
}
```