const paths = {
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  download: "M12 3v13m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  folder: "M3 8V6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1M3 8v10a2 2 0 0 0 2 2h13a2 2 0 0 0 2-1.6L22 10H5.5L3 19",
  backup: "M3 11a9 9 0 1 1 2.6 7.4M3 5.5V11h5.5M12 7v5l3 2",
  settings: "M9.5 4.2 10.4 2h3.2l.9 2.2 2 .9 2.3-.9 2.3 2.3-.9 2.3.8 2 2 1v2.6l-2 1-.8 2 .9 2.2-2.3 2.3-2.3-.9-2 .8-.9 2.2h-3.2l-.9-2.2-2-.8-2.3.9-2.3-2.3.9-2.2-.8-2-2-1v-2.6l2-1 .8-2-.9-2.3 2.3-2.3 2.3.9z M16 13a4 4 0 1 0-8 0 4 4 0 1 0 8 0",
  sliders: "M4 7h5m4 0h7M4 17h9m4 0h3M13 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm4 10a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
  undo: "m9 5-6 6 6 6m-6-6h10a7 7 0 0 1 7 7v1",
  redo: "m15 5 6 6-6 6m6-6H11a7 7 0 0 0-7 7v1",
  down: "m6 9 6 6 6-6",
  right: "m9 6 6 6-6 6",
  left: "m15 6-6 6 6 6",
  volume: "M11 4 5 9H2v6h3l6 5ZM15 9a4.5 4.5 0 0 1 0 6m3-9a8.5 8.5 0 0 1 0 12",
  repeat: "m16 2 4 4-4 4M4 11V9a3 3 0 0 1 3-3h13M8 22l-4-4 4-4m12-1v2a3 3 0 0 1-3 3H4",
  expand: "M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6",
  collapse: "M4 10h6V4m4 0v6h6M4 14h6v6m4 0v-6h6",
  close: "M6 6l12 12M18 6 6 18",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.4",
  music: "M9 17V5l11-2v12M9 9l11-2M9 17c0 4-6 5-6 1s6-5 6-1Zm11-2c0 4-6 5-6 1s6-5 6-1Z",
  piano: "M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM7 4v16m5-16v16m5-16v16M6 5v8h2V5m3 0v8h2V5m3 0v8h2V5",
  start: "M5 5v14m14-1L9 12l10-6v12Z",
  play: "M6 4.5v15l13-7.5Z",
  pause: "M6 5h4v14H6zM14 5h4v14h-4z",
  stop: "M5 5h14v14H5z",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6",
  sidebar: "M3 5h18v14H3zM9 5v14M6 9v2m0 3v2",
};

export function StudioIcon({ name, size = 17 }: { name: keyof typeof paths; size?: number }) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      className="shrink-0"
      viewBox={name === "settings" ? "-1 0 26 26" : "0 0 24 24"}
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      fill={name === "play" || name === "pause" || name === "stop" ? "currentColor" : "none"}
    >
      <path d={paths[name]} />
    </svg>
  );
}
