import { useEffect, useRef, useState } from "react";
import { formatPrerequisites } from "../command.js";
import { useRunningCommand } from "../useRunningCommand.js";
import "@xterm/xterm/css/xterm.css";

const terminalTheme = {
  background: "#0b1520",
  foreground: "#e5edf5",
  cursor: "#9ab4d1",
  selectionBackground: "rgba(79, 105, 164, 0.35)",
  black: "#0b1520",
  red: "#f97c7c",
  green: "#7ddc9b",
  yellow: "#f5d48b",
  blue: "#7aa9ff",
  magenta: "#b18bff",
  cyan: "#7bdff5",
  white: "#e5edf5"
};

// A disconnected stream does not tell us whether the process has exited.
// Keep the session and its Stop control until the runner confirms exit.
export function useTerminalSession({ platformInfo, windows, onError }) {
  const [session, setSession] = useState(null);
  const [starting, setStarting] = useState(false);
  const active = useRef(false);
  const completion = useRef(null);
  const busy = starting || session?.status === "running" ||
    session?.status === "stopping";

  useRunningCommand(busy);

  const startSession = async ({
    title, command, args, env, allowSudo, section, autoMinimizeOnSuccess, trackCompletion
  }) => {
    if (active.current) throw new Error("A terminal session is already active.");
    const requestId = crypto.randomUUID();
    active.current = true;
    setStarting(true);
    let payload;
    try {
      const response = await fetch("/api/terminal/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id: requestId, command, args, env, allowSudo, cwd: platformInfo?.rootDir
        })
      });
      payload = await response.json();
    } catch {
      // The runner may already have started the command. Look up our ID
      // through the stream instead of letting the user launch it again.
      onError("Start response lost. Checking the requested terminal session.");
    } finally {
      setStarting(false);
    }
    if (payload?.error) {
      active.current = false;
      throw new Error(payload.error);
    }
    setSession({
      id: payload?.id || requestId,
      title,
      status: "running",
      minimized: false,
      autoMinimizeOnSuccess,
      commandPreview: formatPrerequisites(command, args, windows, env),
      section
    });
    if (trackCompletion) {
      return new Promise((resolve, reject) => {
        completion.current = { resolve, reject };
      });
    }
  };

  const onToggle = (id) => {
    setSession((current) => current?.id === id
      ? { ...current, minimized: !current.minimized }
      : current);
  };

  const interruptBootstrap = () => {
    completion.current?.reject(
      new Error("Bootstrap interrupted. Check the terminal before restarting.")
    );
    completion.current = null;
  };

  const onStop = async (id) => {
    // A process can handle the interrupt and still report a successful exit.
    interruptBootstrap();
    setSession((current) => {
      if (current?.id !== id || current.status !== "running") return current;
      return { ...current, status: "stopping" };
    });
    try {
      const response = await fetch("/api/terminal/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id })
      });
      if (!response.ok) throw new Error("Unable to stop terminal session.");
    } catch (error) {
      onError(error.message);
      setSession((current) => {
        if (current?.id !== id || current.status !== "stopping") return current;
        return { ...current, status: "running" };
      });
    }
  };

  const onStatusChange = (id, payload) => {
    if (session?.id !== id || (payload.state !== "exit" && !payload.closed)) return;
    if (payload.closed) {
      interruptBootstrap();
      return;
    }
    active.current = false;
    setSession((current) => {
      if (current?.id !== id) return current;
      return {
        ...current,
        status: payload.ok ? "success" : "error",
        minimized: payload.ok && current.autoMinimizeOnSuccess ? true : current.minimized,
        exitCode: payload.exitCode
      };
    });
    completion.current?.resolve(Boolean(payload.ok));
    completion.current = null;
  };

  // A runner restart can lose a session without stopping its child.
  // Release the guard only after the operator confirms it has stopped.
  const onDismiss = () => {
    active.current = false;
    setSession(null);
    onError("");
  };

  return {
    busy,
    startSession,
    terminalProps: { session, onToggle, onStop, onStatusChange, onDismiss, onError }
  };
}

export default function TerminalSession({
  session,
  onToggle,
  onStatusChange,
  onDismiss,
  onError,
  onStop
}) {
  const [prompt, setPrompt] = useState(null);

  const submitPassword = async (event) => {
    event.preventDefault();
    const input = event.currentTarget.elements.password.value;
    setPrompt(null);
    try {
      const response = await fetch("/api/terminal/input", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: session.id, promptId: prompt.promptId, input })
      });
      if (!response.ok) throw new Error();
    } catch {
      onError("Password submission unconfirmed. Stop the command if it is still waiting.");
    }
  };

  const [disconnected, setDisconnected] = useState(false);
  const [retry, setRetry] = useState(0);
  const terminalRef = useRef(null);
  const xtermRef = useRef(null);
  const pendingOutput = useRef([]);
  const cardRef = useRef(null);
  const statusChange = useRef(onStatusChange);

  // An exit updates the parent, which recreates its callbacks. Reopening
  // the same stream would replay the exit and repeat that update forever.
  useEffect(() => {
    statusChange.current = onStatusChange;
  }, [onStatusChange]);

  useEffect(() => {
    let observer = null;
    let terminal = null;
    let fitAddon = null;
    let cancelled = false;

    const setupTerminal = async () => {
      const [{ Terminal }, { FitAddon }] = await Promise.all([
        import("@xterm/xterm"),
        import("@xterm/addon-fit")
      ]);
      if (cancelled) return;

      terminal = new Terminal({
        theme: terminalTheme,
        fontFamily: "Comic Mono NF, monospace",
        fontSize: 12,
        lineHeight: 1.3,
        disableStdin: true
      });
      fitAddon = new FitAddon();
      terminal.loadAddon(fitAddon);
      terminal.open(terminalRef.current);
      fitAddon.fit();

      observer = new ResizeObserver(() => {
        fitAddon.fit();
      });
      observer.observe(terminalRef.current);

      xtermRef.current = terminal;

      if (pendingOutput.current.length) {
        pendingOutput.current.forEach((chunk) => terminal.write(chunk));
        pendingOutput.current = [];
      }
    };

    setupTerminal();

    return () => {
      cancelled = true;
      if (observer) observer.disconnect();
      if (terminal) terminal.dispose();
    };
  }, []);

  useEffect(() => {
    const stream = new EventSource(`/api/terminal/stream/${session.id}`);

    // The runner replays its retained output on every connection. Reset
    // before replay, including automatic retries of the same EventSource.
    stream.onopen = () => {
      setDisconnected(false);
      pendingOutput.current = [];
      xtermRef.current?.reset();
    };

    stream.addEventListener("output", (event) => {
      const payload = JSON.parse(event.data);
      if (payload.chunk) {
        if (xtermRef.current) {
          xtermRef.current.write(payload.chunk);
        } else {
          pendingOutput.current.push(payload.chunk);
        }
      }
    });

    stream.addEventListener("status", (event) => {
      const payload = JSON.parse(event.data);
      statusChange.current(session.id, payload);
      if (payload.state === "exit") {
        setPrompt(null);
        stream.close();
      }
    });

    stream.addEventListener("sudo", (event) => {
      const payload = JSON.parse(event.data);
      if (payload.promptId) setPrompt(payload);
    });

    stream.onerror = () => {
      setPrompt(null);
      if (stream.readyState !== EventSource.CLOSED) return;
      setDisconnected(true);
      statusChange.current(session.id, { state: "stream-error", closed: true });
    };

    return () => {
      stream.close();
    };
  }, [session.id, retry]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    if (!cardRef.current) return;
    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")
      ?.matches;
    const behavior = reduceMotion ? "auto" : "smooth";
    const frame = requestAnimationFrame(() => {
      cardRef.current?.scrollIntoView({ behavior, block: "start" });
    });
    return () => cancelAnimationFrame(frame);
  }, [session.id]);

  const renderStatusIcon = (status) => {
    if (status === "success") {
      return "✅";
    }
    if (status === "error") {
      return "❌";
    }
    if (status === "stopping") {
      return <span className="terminal-spinner" aria-hidden="true" />;
    }
    return <span className="terminal-spinner" aria-hidden="true" />;
  };

  return (
    <section
      className={`terminal-card${session.minimized ? " minimized" : ""}`}
      ref={cardRef}
    >
      <header className="terminal-header">
        <div>
          <p className="terminal-title">{session.title}</p>
          {session.commandPreview && (
            <p className="terminal-command">{session.commandPreview}</p>
          )}
        </div>
        <div className="terminal-controls">
          <span
            className={`terminal-status terminal-status--${session.status}`}
            aria-label={session.status}
            title={session.status}
          >
            {renderStatusIcon(session.status)}
            <span className="sr-only">{session.status}</span>
          </span>
          <button
            type="button"
            className="terminal-stop"
            onClick={() => onStop(session.id)}
            aria-label="Stop session"
            title="Stop session"
            disabled={session.status !== "running"}
          >
            ■
          </button>
          <button
            type="button"
            className="terminal-toggle"
            onClick={() => onToggle(session.id)}
            aria-label={session.minimized ? "Expand terminal" : "Minimize terminal"}
          >
            {session.minimized ? "^" : "v"}
          </button>
        </div>
      </header>
      {disconnected && (
        <div className="panel" role="alert">
          <p>
            Terminal connection lost. The command may still be running.
            Reconnect or check the process on the runner before dismissing this session.
          </p>
          <button type="button" className="button" onClick={() => {
            setDisconnected(false);
            setRetry((current) => current + 1);
          }}>
            Reconnect
          </button>
          <button type="button" className="button ghost" onClick={onDismiss}>
            I verified it stopped
          </button>
        </div>
      )}
      {prompt && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <form key={prompt.promptId} className="modal-card" onSubmit={submitPassword}>
            <h3>Sudo password required</h3>
            <p className="env-muted">{prompt.message}</p>
            <label>
              Password
              <input type="password" name="password" autoComplete="off" />
            </label>
            <div className="modal-actions">
              <button type="submit" className="button">Submit</button>
              <button type="button" className="button ghost" onClick={() => setPrompt(null)}>
                Cancel
              </button>
            </div>
          </form>
        </div>
      )}
      <div className="terminal-body" aria-hidden={session.minimized}>
        <div className="terminal-surface" ref={terminalRef} />
      </div>
    </section>
  );
}
