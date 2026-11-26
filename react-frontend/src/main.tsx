import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Routes, Route } from "react-router-dom"; // Import router components
import "bootstrap/dist/css/bootstrap.min.css";
import "./index.css";
import App from "./App.tsx"; // Main recommendation page component

// Plotly is large; load it only when the visualization page is opened.
const VisualizationPage = lazy(() => import("./pages/VisualizationPage"));

const rootElement = document.getElementById("root");
if (!rootElement) throw new Error("Failed to find the root element");

createRoot(rootElement).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<App />} />
        <Route
          path="/visualization"
          element={
            <Suspense fallback={null}>
              <VisualizationPage />
            </Suspense>
          }
        />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
