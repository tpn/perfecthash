// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from "react";
import { useBlocker } from "react-router-dom";

// Leaving the route loses the process controls without stopping the command.
export function useRunningCommand(running) {
  useBlocker(({ currentLocation, nextLocation }) =>
    running && currentLocation.pathname !== nextLocation.pathname &&
    !window.confirm("The command may still be running. Leave and lose access to its output and controls?")
  );

  useEffect(() => {
    if (!running) return;
    const warn = (event) => {
      event.preventDefault();
      event.returnValue = true;
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [running]);
}
