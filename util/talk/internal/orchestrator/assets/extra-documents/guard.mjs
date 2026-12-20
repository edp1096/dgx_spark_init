// Validates edits against the current segments/revision, then returns the
// updated segments without mutating the input.
function isXmlText(value) {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 0x20) {
      if (code !== 0x9 && code !== 0xa && code !== 0xd) return false;
    } else if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return false;
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return false;
    } else if (code === 0xfffe || code === 0xffff) {
      return false;
    }
  }
  return true;
}

export function validateEdits(segments, edits, revision, expectedRevision) {
  if (typeof revision !== 'string' || revision.length === 0 || revision !== expectedRevision) {
    throw new Error('Revision mismatch: the exact current revision is required');
  }
  if (!Array.isArray(segments)) throw new Error('Segments must be an array');
  if (!Array.isArray(edits)) throw new Error('Edits must be an array');

  const byId = new Map();
  for (const segment of segments) {
    if (!segment || typeof segment !== 'object') throw new Error('Invalid segment');
    if (typeof segment.id !== 'string' || segment.id.length === 0) throw new Error('Invalid segment id');
    if (typeof segment.text !== 'string') throw new Error(`Invalid text for segment "${segment.id}"`);
    if (segment.locked !== undefined && typeof segment.locked !== 'boolean') {
      throw new Error(`Invalid locked flag for segment "${segment.id}"`);
    }
    if (byId.has(segment.id)) throw new Error(`Duplicate segment id: "${segment.id}"`);
    byId.set(segment.id, segment);
  }

  const seenEdits = new Set();
  const replacements = new Map();
  for (const edit of edits) {
    if (!edit || typeof edit !== 'object') throw new Error('Invalid edit');
    if (typeof edit.id !== 'string' || edit.id.length === 0) throw new Error('Invalid edit id');
    if (seenEdits.has(edit.id)) throw new Error(`Duplicate edit id: "${edit.id}"`);
    seenEdits.add(edit.id);

    const segment = byId.get(edit.id);
    if (!segment) throw new Error(`Unknown segment id: "${edit.id}"`);
    if (segment.locked) throw new Error(`Segment is locked: "${edit.id}"`);
    if (typeof edit.expected !== 'string' || segment.text !== edit.expected) {
      throw new Error(`Text mismatch for segment "${edit.id}"`);
    }
    if (typeof edit.text !== 'string') throw new Error(`Invalid replacement text for segment "${edit.id}"`);
    if (edit.text.length === 0) throw new Error(`Empty replacement for segment "${edit.id}"`);
    if (!isXmlText(edit.text)) {
      throw new Error(`Invalid XML character or control in replacement for segment "${edit.id}"`);
    }
    replacements.set(edit.id, edit.text);
  }

  return segments.map((segment) =>
    replacements.has(segment.id) ? { ...segment, text: replacements.get(segment.id) } : segment,
  );
}
