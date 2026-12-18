import type { Finger, NoteEvent, ScoreDocument } from "../domain/types";
import {
  hasMaterializedXmlDom,
  parseMusicXmlDomIndex,
  type XmlDomDeps,
} from "./parser";
import { createNsElement, findDirectChild } from "./xmlHelpers";

const POST_NOTATIONS_TAGS = new Set(["lyric", "play", "listen"]);

function findPrimaryFingering(technicalEl: Element): Element | null {
  for (let i = 0; i < technicalEl.children.length; i++) {
    const child = technicalEl.children[i];
    if (child.localName !== "fingering" && child.tagName !== "fingering") {
      continue;
    }
    if (
      child.getAttribute("alternate") === "yes" ||
      child.getAttribute("substitution") === "yes"
    ) {
      continue;
    }
    return child;
  }
  return null;
}

function insertNotationsInXsdOrder(xmlDoc: Document, noteEl: Element): Element {
  const existing = findDirectChild(noteEl, "notations");
  if (existing) {
    return existing;
  }

  const notationsEl = createNsElement(xmlDoc, "notations");
  let insertBeforeEl: Element | null = null;
  for (let i = 0; i < noteEl.children.length; i++) {
    const child = noteEl.children[i];
    if (POST_NOTATIONS_TAGS.has(child.localName)) {
      insertBeforeEl = child;
      break;
    }
  }

  if (insertBeforeEl) {
    noteEl.insertBefore(notationsEl, insertBeforeEl);
  } else {
    noteEl.appendChild(notationsEl);
  }
  return notationsEl;
}

export interface WriteFingeringsOptions {
  ignoreExistingFingerings?: boolean;
  forceWriteNoteUids?: Set<string>;
}

function applyFingeringsToDom(
  xmlDoc: Document,
  noteElementsByUid: Map<string, Element>,
  originalFingeringByUid: Map<string, Element> | undefined,
  noteEvents: NoteEvent[],
  fingerByNoteUid: Record<string, Finger>,
  options?: WriteFingeringsOptions
): void {
  const ignoreExisting = Boolean(options?.ignoreExistingFingerings);
  const forceWriteNoteUids = options?.forceWriteNoteUids;

  for (const event of noteEvents) {
    if (event.isTieStop) {
      continue;
    }
    const finger = fingerByNoteUid[event.noteUid];
    if (!finger) {
      continue;
    }
    const noteEl = noteElementsByUid.get(event.noteUid);
    if (!noteEl) {
      continue;
    }

    const isForced = forceWriteNoteUids?.has(event.noteUid) ?? false;
    if (!ignoreExisting && event.anchorRawPreserved && !isForced) {
      const originalClone = originalFingeringByUid?.get(event.noteUid);
      const notationsCheck = findDirectChild(noteEl, "notations");
      const technicalCheck = notationsCheck ? findDirectChild(notationsCheck, "technical") : null;
      const existingFingering = technicalCheck ? findPrimaryFingering(technicalCheck) : null;

      if (originalClone) {
        if (existingFingering && existingFingering.isEqualNode(originalClone)) {
          continue;
        }
        const restored = originalClone.cloneNode(true) as Element;
        const notationsEl = notationsCheck ?? insertNotationsInXsdOrder(xmlDoc, noteEl);
        let technicalEl = technicalCheck ?? findDirectChild(notationsEl, "technical");
        if (!technicalEl) {
          technicalEl = createNsElement(xmlDoc, "technical");
          notationsEl.appendChild(technicalEl);
        }
        if (existingFingering) {
          technicalEl.replaceChild(restored, existingFingering);
        } else {
          technicalEl.appendChild(restored);
        }
        continue;
      }

      const currentText = (existingFingering?.textContent ?? "").trim();
      if (
        !existingFingering ||
        currentText === String(event.anchorFinger) ||
        currentText.startsWith(`${event.anchorFinger}-`)
      ) {
        continue;
      }
    }

    const notationsEl = insertNotationsInXsdOrder(xmlDoc, noteEl);
    let technicalEl = findDirectChild(notationsEl, "technical");
    if (!technicalEl) {
      technicalEl = createNsElement(xmlDoc, "technical");
      notationsEl.appendChild(technicalEl);
    }

    const placement = event.hand === "LH" ? "below" : "above";
    let fingeringEl = findPrimaryFingering(technicalEl);
    if (!fingeringEl) {
      fingeringEl = createNsElement(xmlDoc, "fingering");
      fingeringEl.setAttribute("placement", placement);
      technicalEl.appendChild(fingeringEl);
    } else if (!fingeringEl.hasAttribute("placement")) {
      fingeringEl.setAttribute("placement", placement);
    }

    fingeringEl.textContent = String(finger);
  }
}

function serializeXmlDom(xmlDoc: Document, xmlDeclaration: string, deps?: XmlDomDeps): string {
  const SerializerCtor = deps?.XMLSerializer ?? globalThis.XMLSerializer;
  if (!SerializerCtor) {
    throw new Error("XMLSerializer is not available in this environment.");
  }

  const serializer = new SerializerCtor();
  let serialized = serializer.serializeToString(xmlDoc);
  serialized = serialized.replace(/^<\?xml\s[^?]*\?>\s*/i, "");

  return `${xmlDeclaration}\n${serialized}`;
}

/**
 * Losslessly write deduced fingerings back into the ScoreDocument DOM tree
 * following MusicXML 4.0 XSD child ordering and namespace rules.
 */
export function writeFingeringsToScore(
  scoreDoc: ScoreDocument,
  fingerByNoteUid: Record<string, Finger>,
  options?: WriteFingeringsOptions
): void {
  applyFingeringsToDom(
    scoreDoc.xmlDoc,
    scoreDoc.noteElementsByUid,
    scoreDoc.originalFingeringByUid,
    scoreDoc.noteEvents,
    fingerByNoteUid,
    options
  );
}

/**
 * Serialize a ScoreDocument back to a MusicXML string, preserving the original
 * <?xml ...?> declaration and <!DOCTYPE ...> declaration.
 */
export function serializeScoreDocument(
  scoreDoc: ScoreDocument,
  deps?: XmlDomDeps
): string {
  return serializeXmlDom(scoreDoc.xmlDoc, scoreDoc.xmlDeclaration, deps);
}

/**
 * Losslessly writes fingerings and serializes to MusicXML without retaining a persistent
 * XML DOM on `scoreDoc`. When `scoreDoc` already has a materialized DOM (e.g. caller edited
 * `scoreDoc.xmlDoc` directly), writes into that DOM to preserve caller mutations.
 */
export function writeFingeringsToXml(
  scoreDoc: ScoreDocument,
  fingerByNoteUid: Record<string, Finger>,
  options?: WriteFingeringsOptions,
  deps?: XmlDomDeps
): string {
  if (scoreDoc.rawXmlText && !hasMaterializedXmlDom(scoreDoc)) {
    const { xmlDoc, noteElementsByUid, originalFingeringByUid } = parseMusicXmlDomIndex(
      scoreDoc.rawXmlText,
      deps
    );
    applyFingeringsToDom(
      xmlDoc,
      noteElementsByUid,
      originalFingeringByUid,
      scoreDoc.noteEvents,
      fingerByNoteUid,
      options
    );
    return serializeXmlDom(xmlDoc, scoreDoc.xmlDeclaration, deps);
  }

  writeFingeringsToScore(scoreDoc, fingerByNoteUid, options);
  return serializeScoreDocument(scoreDoc, deps);
}
