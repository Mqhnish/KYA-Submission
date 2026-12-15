# Finals deck

`index.html` is the whole deck: one offline file with no external requests. Open it in Chrome and press F for
full screen. It is laid out at 1600×900 and scales to the projector. Right arrow or click moves on one build step,
and the slide number in the URL (`#7`) jumps to a slide.

## Editing
- The results slides use the saved A20 summary in `eval/results-human-fix.json` through `scores.py`. A20 reused an evaluated split. Verify appendix figures against the same file.
- Press N to show the script on the presentation screen. Use the up and down arrows to scroll.
  Press N again to hide it. Live trust scores appear on the dashboard during the demo.
- Each slide is one file in `src/slides/`. `head.html` and `tail.html` hold the shared engine.
- Rebuild with `python report/slides/build.py`, then commit `index.html` with the source change.
- Type: Anek Latin for headings and Mukta for text, the dashboard's fonts (`dashboard/fonts`, SIL OFL). The build
  embeds them, so the deck looks the same on any laptop. Georgia italic sets the accent word in each title.
- Colour: use the tokens at the top of `src/head.html`, not raw hex. The four decisions have fixed colours, checked
  for colour-blind separation on paper and lime: `--allow` green, `--stepup` blue, `--hold` amber, `--block` red.
- Backgrounds follow who is speaking. Mohnish and Sujit present on ink (1-4, 6, 13, 14, B3, B5). Arnav and Anay
  present on paper (5, 10, 11, 12, B1, B2, B4). The shared proof slides, the sealed test set, the receipt trail and the
  live demo, are lime (7-9). A new slide takes its speaker's background.
- On ink, the cost chart uses its own checked colours: allow #36a571, step-up #5a8fdc, hold #d4891c, and a neutral
  block line labelled by name.
- Font sizes come from one scale: 18, 20, 22, 24, 26, 28, 32, 36, 40, 48, 56, 64, 80, 112, 150.

Slides 1 to 14 are the talk; B1 to B5 are the Q&A appendix.
