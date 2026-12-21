// Names and descriptions for the models, from their manifest entries, shared
// by the index's preview and the 3D viewer.

/** "flagship-digital-deck" → "Flagship digital deck". */
export const humanize = (id) => {
  const text = String(id).replace(/-/g, ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
};

export const formatCount = (n) => n.toLocaleString('en-GB');
export const formatBytes = (bytes) => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(2)} MB` : `${Math.round(bytes / 1e3)} kB`);

/** A model's kind and a one-line summary, from what its manifest entry carries. */
export function describe(id, model) {
  if (model.crowd) {
    const { bodies, outfits, hair, animations } = model.crowd;
    const clips = animations ? Object.keys(animations.clips).length : 0;
    return {
      kind: 'Crowd',
      summary: `${bodies.length} rigged people on one shared skeleton, with ${outfits.length} outfit cuts, ${hair.length} hair styles and two levels of detail${clips ? `, and ${clips} baked animation clips` : ''}. Shown here one person at a time, in their bind pose, in plain colours in place of the tints the game fills in.`,
    };
  }
  const controls = model.nodes.length;
  if (/sampler/.test(id)) return { kind: 'Sampler', summary: `A step sampler built from its gear manifest: a pad lattice, step LEDs and ${controls} named nodes the game drives.` };
  if (/deck/.test(id)) return { kind: 'Deck', summary: `A digital deck built from its gear manifest: jog wheel, screen, transport and ${controls} named nodes the game drives.` };
  return { kind: 'Model', summary: `${controls} named nodes.` };
}
