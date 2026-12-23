# Yapper design system

This file is the source of truth for how Yapper looks and moves. Follow it when changing `index.html`.
It exists so the UI stays consistent and does not drift back to generic "AI app" styling.

## Idea

Yapper is a voice assistant. The page should feel like a quiet, well-made tool: black and white, flat,
confident type, and almost no decoration. The only color on the page is the avatar, because the avatar is
the character. Everything else earns its place by helping someone ask a question or hear the answer.

## Rules that keep it from looking AI-made

Do not add any of these (from the "20 reasons your app looks vibecoded" list and the 2026 variants):

- Purple/blue gradients, gradient text, grain over gradients, glow shadows, glassmorphism (`backdrop-filter`).
- Emojis in headings or UI. Icon-in-a-box rows ("three icon boxes"). Badges or eyebrow labels above titles.
- Cards around everything. Colored left-border cards. Untouched component-library defaults.
- Fade-in-on-scroll, cursor-following beams, hover that only fades opacity.
- Inter/Space Grotesk/Instrument Serif styling, serif-italic accent words, bone-and-orange palettes.
- Em dashes, buzzword copy ("revolutionize", "seamless", "unlock"), vague promises.
- Inconsistent spacing or more than the type sizes listed below.

Copy is specific and plain. Say what the thing does ("Yapper answers out loud. It checks the real weather
instead of guessing.") not what it "empowers".

## Tokens

### Color (black and white only; the avatar is the single exception)

| Token | Value | Use |
|---|---|---|
| `--bg` | `#0b0b0c` | page |
| `--surface` | `#151516` | inputs, popovers, active rows |
| `--surface-2` | `#1f1f21` | hover |
| `--line` | `rgba(255,255,255,.10)` | decorative hairlines and dividers only |
| `--line-strong` | `rgba(255,255,255,.40)` | outlines of controls (inputs, secondary buttons, switch); 3.9:1 on the page |
| `--text` | `#f5f5f5` | primary text (contrast about 18:1 on `--bg`) |
| `--muted` | `#a3a3a8` | secondary text (contrast about 7.7:1 on `--bg`) |
| `--inverse` | `#f5f5f5` on `#0b0b0c` | primary buttons: white fill, black text |

Muted text never goes darker than `--muted` (keeps WCAG AA, avoids low-contrast dark mode). Anything that outlines a
control uses `--line-strong` (non-text contrast needs 3:1); `--line` is for dividers where meaning doesn't depend on the line.

### Type

Display: Bebas Neue (embedded), uppercase by nature. Used for the wordmark, the main headline, and state
labels only. Body: the system UI stack (`ui-sans-serif, system-ui`). One scale, nothing else:

| Token | Size / line | Weight | Use |
|---|---|---|---|
| `--t-caption` | 12 / 16 | 400 | legal line, hints |
| `--t-body-sm` | 14 / 20 | 400 | labels, sidebar rows, buttons |
| `--t-body` | 16 / 26 | 400 | chat text and inputs (16 stops iOS zoom) |
| `--t-title` | 20 / 28 | 500 | section titles |
| `--t-heading` | 32 / 36 | 600 | auth card heading |
| `--t-display` | 48 to 96, line .95 | Bebas | page headline (scales with the window) |
| `--t-wordmark` | 32 / 32 | Bebas | wordmark |
| `--t-state` | 40 to 56 | Bebas | voice-mode state label |

`text-wrap: balance` on headings, `text-wrap: pretty` on paragraphs. Numbers that change use
`font-variant-numeric: tabular-nums`. Chat line length is capped near 68 characters.

### Spacing (4px base, use only these)

`--s1: 4` `--s2: 8` `--s3: 12` `--s4: 16` `--s5: 24` `--s6: 32` `--s7: 48` `--s8: 64`

### Shape and depth

Radii: `--r1: 8` (controls), `--r2: 14` (surfaces), `--r-pill: 999`. Borders are 1px hairlines.
No shadows except on popovers (a single soft shadow so they read as floating).

### Motion

One curve: `--ease: cubic-bezier(0.2, 0.8, 0.2, 1)`. Durations: `--fast: 120ms`, `--base: 200ms`, `--slow: 320ms`.
Animate only `transform` and `opacity` (plus `background-color` for hover). Never `transition: all`.
Buttons press down (`scale(.97)`). Hover effects only under `@media (hover: hover)`.
Everything is disabled or reduced under `prefers-reduced-motion`.

## Micro-interactions (the "high-craft" set; keep them)

- **Toggle squash:** the voice switch knob stretches while it slides and lands round.
- **Hold to confirm:** deleting a chat needs a press-and-hold; letting go early drains it back.
- **Magnetic button:** send and the voice-mode mic lean toward the cursor (a few pixels).
- **Tab pill glide:** the Log in / Sign up pill slides, front edge first.
- **Skeleton handoff:** loading rows are shimmering placeholders that reveal the real rows, no hard swap.
- **Button to progress:** the submit button becomes a progress bar while the request runs, then turns back.
- **Origin-aware menu:** the chat menu grows from the button that opened it.
- **Search expand:** the sidebar search icon unrolls into a field.
- **Rolling counter:** "messages left today" digits roll when the number changes.
- **Avatar eyes follow the cursor** and the head tilts slightly.

## Components

- **Primary button:** white fill, black text, 44px min height, `--r1`. Hover: slightly lifted (`translateY(-1px)`), not faded.
- **Secondary button:** transparent, 1px `--line-strong` border. Hover: `--surface-2`.
- **Row (conversation):** 44px target, text only, truncates; active row uses `--surface` fill (no side border).
- **Input:** `--surface` fill, 1px `--line`, focus: `--line-strong` plus a 2px outline offset by 2px. No glow.
- **Toast:** bottom center, `--surface` with a hairline, 4s, `role="status"`. Used for success and error messages.
- **Popover:** `--surface`, hairline border, `--r2`, one soft shadow, `transform-origin` at its trigger.

## Layout

- Sidebar on desktop (260px), slide-over menu under 860px. Chat column max 720px, left aligned.
- The welcome screen is left aligned, not a centered hero. Suggestions are plain list rows, not a grid of cards.
- No horizontal scroll at 320px wide. Touch targets are at least 44x44.

## Basics checklist (keep true)

Favicon and `theme-color`; page title and meta description; Open Graph tags; a real 404 page; empty states for
the chat list and search; success and error messages as toasts; mobile menu; no horizontal overflow; no
placeholder or lorem text; keyboard focus always visible.

## Prompt for agents

When editing the UI: read this file first, reuse the tokens above, do not introduce a new color, font size, spacing
value or easing curve, and check the result in a real browser at desktop and 375px widths before pushing.

## The face

One moving face per screen, at the top (front page, chat, voice mode). It stays fixed in place; only its eyeballs move. It thinks, listens and talks. No other faces anywhere.

## Front page

Layout ideas from MotionSites' free "Fiverooms" page, in our colors, type and words: a very large left-aligned headline over a faint wall of example questions, a statement that lights up on scroll, three number tiles, then questions in two columns. No accent color. Scroll drives the motion (headline split, pinned 3D card stack with a waveform, pinned word-lit statement, counting tiles, sliding outline type); with reduced motion everything is static. This overrides the earlier no-scroll-animation rule, for the front page only.

## Logo

A golden retriever head, transparent background (`logo/`). The app layers that art so the eyes follow the cursor, the ears flap when it talks, it blinks, and it barks on request or when tapped. It is the one colored thing in the interface.

No looping zoom or breathing on the dog or the mic.

The dog never moves, tilts or zooms as a whole, and nothing on it moves while idle except the eyeballs following the cursor. Ears and jaw move only while it talks or barks.

The eyes keep the art's soft brown look: no whites. Only the iris and glint shift a few percent.
