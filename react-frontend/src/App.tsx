import { useEffect, useRef, useState, FormEvent } from "react";
import { Link } from "react-router-dom";
import "bootstrap-icons/font/bootstrap-icons.css";
import "./App.css";
import { fetchRecommendations, RecommendResponse } from "./api";
import FollowUpChat from "./components/FollowUpChat";

const QUICK_QUERIES = [
  "BIM for construction projects",
  "Sustainable materials and energy efficiency",
  "IoT and smart buildings",
  "Construction project management",
];

// Helper function to determine badge color based on score
const getBadgeColor = (score: number): string => {
  if (score >= 80) return "success";
  if (score >= 60) return "primary";
  if (score >= 40) return "info";
  if (score >= 20) return "warning";
  return "secondary";
};

function App() {
  const [prompt, setPrompt] = useState<string>("");
  const [result, setResult] = useState<RecommendResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [isGuidanceOpen, setIsGuidanceOpen] = useState<boolean>(false);
  const [searchCount, setSearchCount] = useState<number>(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const runSearch = async (query: string) => {
    const trimmed = query.trim();
    if (!trimmed) {
      setError("Please enter your learning interests.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetchRecommendations(trimmed, controller.signal);
      setResult(response);
      setSearchCount((count) => count + 1);
      if (response.recommendations.length === 0) {
        setError(
          "No courses in the catalog match that topic. Try a construction, energy, or built-environment subject.",
        );
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof Error ? err.message : "Search failed. Please try again.");
    } finally {
      if (!controller.signal.aborted) setIsLoading(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    runSearch(prompt);
  };

  const handleQuickQuery = (query: string) => {
    setPrompt(query);
    runSearch(query);
  };

  const recommendations = result?.recommendations ?? [];
  const related = result?.related_courses ?? [];

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-header__text">
          <h1>Skills4Deca Course Recommendations</h1>
          <p>
            AI course advisor for construction professionals and students,
            covering courses from TalTech, VilniusTech and RTU.
          </p>
        </div>
        <Link to="/visualization" className="header-link">
          View course visualizations
        </Link>
      </header>

      <div className="app-layout">
        <aside className="search-panel">
          <div className="panel-card">
            <h2 className="panel-title">Search the catalog</h2>
            <form onSubmit={handleSubmit}>
              <label htmlFor="interestPrompt" className="panel-label">
                Describe what you want to learn
              </label>
              <textarea
                id="interestPrompt"
                className="panel-textarea"
                rows={5}
                maxLength={500}
                placeholder="Example: I want to learn about BIM for construction projects, energy efficiency in buildings, or sustainable materials..."
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) handleSubmit(e);
                }}
                disabled={isLoading}
              />

              <div className="panel-actions">
                <button
                  type="submit"
                  id="submitBtn"
                  className="primary-btn"
                  disabled={isLoading}
                >
                  {isLoading ? "Searching..." : "Get recommendations"}
                </button>
              </div>

              <div className="quick-queries">
                <p className="quick-queries__label">Quick guidance</p>
                <div className="quick-queries__chips">
                  {QUICK_QUERIES.map((query) => (
                    <button
                      key={query}
                      type="button"
                      className="query-chip"
                      onClick={() => handleQuickQuery(query)}
                      disabled={isLoading}
                    >
                      {query}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="secondary-link"
                  onClick={() => setIsGuidanceOpen(true)}
                >
                  Full guidance panel
                </button>
              </div>
            </form>
          </div>
        </aside>

        <main className="results-panel">
          <div className="results-header">
            <div>
              <h2>Recommendations</h2>
              <p className="results-subtitle">
                {result && recommendations.length > 0
                  ? `${recommendations.length} matching course${recommendations.length === 1 ? "" : "s"}`
                  : "Run a search to view recommended courses."}
              </p>
            </div>
          </div>

          {isLoading && (
            <div className="search-loading" role="status">
              <div className="loading-spinner"></div>
              <span>Matching your goal against the full course catalog...</span>
            </div>
          )}

          {error && (
            <div id="errorMessage" className="alert alert-danger" role="alert">
              {error}
            </div>
          )}

          {!isLoading && recommendations.length > 0 && (
            <div id="resultsContainer" className="results-container">
              <div id="recommendationsList">
                {recommendations.map((rec) => (
                  <div key={rec.course_id} className="card recommendation-card">
                    <div className="card-header">
                      <h5 className="course-title mb-0">{rec.course_title}</h5>
                      <p className="text-muted mb-2">
                        <i className="bi bi-building"></i> {rec.university}
                      </p>
                      <div className="course-metrics">
                        <span
                          className={`badge bg-${getBadgeColor(rec.relevance_score * 100)}`}
                          title="How closely this course matches your goal"
                        >
                          {Math.round(rec.relevance_score * 100)}% Relevance
                        </span>
                      </div>
                    </div>
                    <div className="card-body">
                      {rec.course_summary && (
                        <>
                          <h6 className="card-subtitle mb-2 text-muted">
                            Course Summary
                          </h6>
                          <p className="course-summary">{rec.course_summary}</p>
                        </>
                      )}
                      <h6 className="card-subtitle mb-2 text-muted">
                        Why this course is relevant
                      </h6>
                      <p className="course-explanation">{rec.reason}</p>
                      {rec.matched_concepts.length > 0 && (
                        <>
                          <h6 className="card-subtitle mb-2 text-muted">
                            Matched Topics
                          </h6>
                          <div className="d-flex flex-wrap gap-1">
                            {rec.matched_concepts.map((concept) => (
                              <span
                                key={concept}
                                className="badge bg-light text-dark border"
                              >
                                {concept}
                              </span>
                            ))}
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                ))}
              </div>

              {related.length > 0 && (
                <section className="related-courses" aria-label="Related courses">
                  <h3 className="section-heading">
                    <i className="bi bi-compass"></i> Also worth a look
                  </h3>
                  <div className="related-grid">
                    {related.map((course) => (
                      <div key={course.course_id} className="related-card">
                        <h6 className="related-card__title">{course.course_title}</h6>
                        <p className="related-card__university">
                          <i className="bi bi-building"></i> {course.university_short || course.university}
                        </p>
                        <p className="related-card__reason">{course.reason}</p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              <FollowUpChat
                key={searchCount}
                query={result?.query ?? ""}
                recommendedIds={recommendations.map((rec) => rec.course_id)}
                relatedIds={related.map((course) => course.course_id)}
              />
            </div>
          )}
        </main>

        <aside className={`guidance-panel ${isGuidanceOpen ? "open" : ""}`}>
          <div className="guidance-header">
            <h3>Query Examples & Tips</h3>
            <button
              type="button"
              className="guidance-close"
              onClick={() => setIsGuidanceOpen(false)}
            >
              Close
            </button>
          </div>
          <div className="guidance-body">
            <section>
              <h4>Multi-concept queries</h4>
              <p className="section-intro">
                Combine multiple technologies for comprehensive results.
              </p>
              <div className="guidance-actions">
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I want to learn about BIM implementation combined with IoT sensors for smart construction monitoring and facility management",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  BIM + IoT + Smart Monitoring
                  <span className="guidance-btn__meta">
                    Digital twins, real-time monitoring, facility management
                  </span>
                </button>
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I need courses covering sustainable materials, renewable energy systems, and green building certification processes like LEED or BREEAM",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  Sustainability + Energy + Certification
                  <span className="guidance-btn__meta">
                    Green materials, renewable energy, building certification
                  </span>
                </button>
              </div>
            </section>

            <section>
              <h4>Technology-specific queries</h4>
              <p className="section-intro">
                Focus on specific technologies and tools.
              </p>
              <div className="guidance-actions">
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I'm looking for courses specifically about 3D laser scanning, photogrammetry, and point cloud processing for construction surveying",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  3D Scanning & Surveying
                  <span className="guidance-btn__meta">
                    Laser scanning, photogrammetry, point cloud processing
                  </span>
                </button>
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I want to learn about computational design, parametric modeling, and digital fabrication in construction",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  Computational Design
                  <span className="guidance-btn__meta">
                    Parametric modeling, digital fabrication, algorithmic design
                  </span>
                </button>
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I need courses on artificial intelligence and machine learning applications in construction management and predictive maintenance",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  AI & Machine Learning
                  <span className="guidance-btn__meta">
                    AI applications, predictive maintenance, construction
                    analytics
                  </span>
                </button>
              </div>
            </section>

            <section>
              <h4>Application-focused queries</h4>
              <p className="section-intro">
                Describe specific use cases and applications.
              </p>
              <div className="guidance-actions">
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I'm a project manager who needs to learn about construction scheduling, delay analysis, and risk management techniques for large infrastructure projects",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  Project Management Applications
                  <span className="guidance-btn__meta">
                    Scheduling, delay analysis, risk management for
                    infrastructure
                  </span>
                </button>
                <button
                  type="button"
                  className="guidance-btn"
                  onClick={() => {
                    setPrompt(
                      "I want to learn about retrofitting existing buildings for energy efficiency, HVAC system optimization, and building performance simulation",
                    );
                    setIsGuidanceOpen(false);
                  }}
                >
                  Building Retrofit & Performance
                  <span className="guidance-btn__meta">
                    Energy retrofitting, HVAC optimization, performance
                    simulation
                  </span>
                </button>
              </div>
            </section>

            <section>
              <h4>Tips for better results</h4>
              <ul className="tips-list">
                <li>
                  <strong>Be specific:</strong> Use exact technologies ("BIM",
                  "IoT sensors", "energy modeling").
                </li>
                <li>
                  <strong>Use industry terms:</strong> Professional terminology
                  helps the advisor match courses.
                </li>
                <li>
                  <strong>Combine concepts:</strong> Mix related topics for more
                  comprehensive results.
                </li>
                <li>
                  <strong>Describe the context:</strong> Mention your role,
                  project type, or desired outcome.
                </li>
              </ul>
            </section>
          </div>
        </aside>
      </div>

      <footer className="app-footer">
        <p>Skills4Deca Project</p>
      </footer>
    </div>
  );
}

export default App;
