import { useCallback, useLayoutEffect, useMemo, useRef, useState, type SVGProps } from "react";

interface Callbacks {
  onVirtualNoteOn?: (midi: number, velocity: number) => void;
  onVirtualNoteOff?: (midi: number) => void;
  onAuditionMidi?: (midi: number) => void;
}

/** One attack per pitch until the last finger on that key lifts. */
export function usePianoKeys(callbacks: Callbacks) {
  const held = useRef(new Map<number | string, number>());
  const timers = useRef(new Map<number, number>());
  const latest = useRef(callbacks);
  latest.current = callbacks;
  const [sounding, setSounding] = useState(() => new Set<number>());

  const release = useCallback((id: number | string) => {
    const midi = held.current.get(id);
    if (midi === undefined) return;
    held.current.delete(id);
    if (Array.from(held.current.values()).includes(midi)) return;
    latest.current.onVirtualNoteOff?.(midi);
    setSounding(new Set(held.current.values()));
  }, []);

  const press = useCallback((id: number | string, midi: number) => {
    release(id);
    const alreadyDown = Array.from(held.current.values()).includes(midi);
    held.current.set(id, midi);
    if (alreadyDown) return;
    setSounding(new Set(held.current.values()));
    latest.current.onVirtualNoteOn?.(midi, 96);
    latest.current.onAuditionMidi?.(midi);
  }, [release]);

  useLayoutEffect(() => {
    const releaseAll = () => {
      timers.current.forEach(timer => window.clearTimeout(timer));
      timers.current.clear();
      const pitches = new Set(held.current.values());
      held.current.clear();
      pitches.forEach(midi => latest.current.onVirtualNoteOff?.(midi));
      if (pitches.size) setSounding(new Set());
    };
    window.addEventListener("blur", releaseAll);
    return () => {
      window.removeEventListener("blur", releaseAll);
      releaseAll();
    };
  }, []);

  const handlerCache = useMemo(() => new Map<number, SVGProps<SVGGElement>>(), []);

  const handlers = useCallback((midi: number): SVGProps<SVGGElement> => {
    const cached = handlerCache.get(midi);
    if (cached) return cached;
    const created: SVGProps<SVGGElement> = {
      onPointerDown(event) {
        if (event.pointerType === "mouse") return;
        event.preventDefault();
        event.currentTarget.setPointerCapture?.(event.pointerId);
        press(event.pointerId, midi);
      },
      onPointerUp: event => release(event.pointerId),
      onPointerCancel: event => release(event.pointerId),
      onLostPointerCapture: event => release(event.pointerId),
      onMouseDown: event => { if (event.button === 0) press(`mouse-${midi}`, midi); },
      onMouseUp: () => release(`mouse-${midi}`),
      onMouseLeave: () => release(`mouse-${midi}`),
      onClick(event) {
        // A pointer click has already sounded. Support standalone activation as a short tap.
        if (event.detail !== 0) return;
        const id = -midi;
        window.clearTimeout(timers.current.get(id));
        press(id, midi);
        timers.current.set(id, window.setTimeout(() => {
          timers.current.delete(id);
          release(id);
        }, 180));
      },
    };
    handlerCache.set(midi, created);
    return created;
  }, [handlerCache, press, release]);
  return { sounding, handlers };
}
