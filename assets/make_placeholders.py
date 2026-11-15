"""Writes the 'to be released' placeholder figures used in README.md (assets/fig-*.svg)."""
from pathlib import Path
FIGS = {
    'fig-teaser': ('Teaser', 'Perception vs. reasoning on grid-world games'),
    'fig-tasks': ('Task overview', 'E0 · E1/E2 · E3 · E4 · E0+ · Maze'),
    'fig-main-results': ('Main results', 'All models × tasks × input modality'),
    'fig-image-vs-text': ('Image vs. text gap', 'Same board, rendered image vs. text grid'),
    'fig-e0plus': ('Closed-loop play (E0+)', 'Solve rate vs. actions per turn K = 3 / 5 / 7'),
    'fig-finetune': ('Fine-tuning study', 'Vision-only vs. language-model fine-tuning'),
    'fig-thinking': ('Thinking length', 'Output tokens per turn, base vs. fine-tuned'),
}
SVG = '''<svg xmlns="http://www.w3.org/2000/svg" width="880" height="300" viewBox="0 0 880 300">
<rect x="1" y="1" width="878" height="298" rx="14" fill="#f6f8fa" stroke="#d0d7de" stroke-width="2" stroke-dasharray="8 6"/>
<text x="440" y="128" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="30" font-weight="700" fill="#24292f">{t}</text>
<text x="440" y="170" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="18" fill="#57606a">{s}</text>
<rect x="355" y="198" width="170" height="36" rx="18" fill="#ddf4ff" stroke="#54aeff"/>
<text x="440" y="222" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="700" fill="#0969da">to be released</text>
</svg>
'''
for k, (t, s) in FIGS.items():
    (Path(__file__).parent / f'{k}.svg').write_text(SVG.format(t=t, s=s))
