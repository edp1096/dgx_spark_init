import test from 'node:test';
import assert from 'node:assert/strict';
import { attachmentKind, canPreviewVideo, hasFileDrag, isSupportedAttachmentFile } from './attachments.js';

test('accepts supported media and document files with MIME or extension fallbacks', () => {
  assert.equal(isSupportedAttachmentFile({ name: 'photo.png', type: 'image/png' }), true);
  assert.equal(isSupportedAttachmentFile({ name: 'voice.wav', type: '' }), true);
  assert.equal(isSupportedAttachmentFile({ name: 'clip.wmv', type: 'application/octet-stream' }), true);
	assert.equal(isSupportedAttachmentFile({ name: 'notes.txt', type: 'text/plain' }), true);
	assert.equal(isSupportedAttachmentFile({ name: 'manual.pdf', type: 'application/pdf' }), true);
	assert.equal(isSupportedAttachmentFile({ name: 'slides.pptx', type: '' }), true);
	assert.equal(isSupportedAttachmentFile({ name: 'audio-without-extension', type: 'application/octet-stream' }), true);
});

test('accepts reference audio containers and delegates unknown bytes to server validation', () => {
  for (const name of ['voice.flac','voice.oga','voice.opus','voice.aac','voice.aiff','voice.amr','voice.ape','voice.mka']) assert.equal(isSupportedAttachmentFile({name,type:''}),true);
  assert.equal(isSupportedAttachmentFile({name:'program.exe',type:'application/x-msdownload'}),false);
});

test('recognizes file drags without depending on a file input change event', () => {
  assert.equal(hasFileDrag({ files: [], items: [{ kind: 'file' }], types: ['Files'] }), true);
  assert.equal(hasFileDrag({ files: [], items: [{ kind: 'string' }], types: ['text/plain'] }), false);
});

test('classifies attachments and limits inline video previews to browser-friendly formats', () => {
  assert.equal(isSupportedAttachmentFile({ name: 'report.hwp', type: '' }), true);
  assert.equal(attachmentKind({ name: 'report.hwp', mime: 'application/x-hwp' }), 'document');
  assert.equal(attachmentKind({ name: 'report.hwpx', mime: 'application/vnd.hancom.hwpx' }), 'document');
  assert.equal(attachmentKind({ name: 'voice.ogg', mime: 'audio/ogg' }), 'audio');
  assert.equal(attachmentKind({ name: 'movie.ogg', mime: 'video/ogg' }), 'video');
  assert.equal(attachmentKind({ name: 'photo.webp', mime: 'image/webp' }), 'image');
	assert.equal(attachmentKind({ name: 'manual.pdf', mime: 'application/pdf' }), 'document');
  assert.equal(canPreviewVideo({ mime: 'video/mp4' }), true);
  assert.equal(canPreviewVideo({ mime: 'video/x-ms-wmv' }), false);
});
