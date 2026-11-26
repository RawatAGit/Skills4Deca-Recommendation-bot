export interface Recommendation {
  course_id: string;
  course_title: string;
  university: string;
  university_short: string;
  course_summary: string;
  relevance_score: number;
  reason: string;
  matched_concepts: string[];
}

export interface RelatedCourse {
  course_id: string;
  course_title: string;
  university: string;
  university_short: string;
  course_summary: string;
  reason: string;
}

export interface RecommendResponse {
  query: string;
  recommendations: Recommendation[];
  related_courses: RelatedCourse[];
  total_results: number;
  cached: boolean;
  processing_time_s: number;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  messages: ChatMessage[];
  query: string;
  recommended_ids: string[];
  related_ids: string[];
}

async function postJson<T>(
  url: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      payload.error || `Request failed (${response.status}). Please try again.`,
    );
  }
  return payload as T;
}

export const fetchRecommendations = (query: string, signal?: AbortSignal) =>
  postJson<RecommendResponse>("/api/recommend", { query, top_k: 5 }, signal);

export const sendChat = (request: ChatRequest) =>
  postJson<{ reply: string }>("/api/chat", request);
