import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatMessage, sendChat } from "../api";

interface FollowUpChatProps {
  query: string;
  recommendedIds: string[];
  relatedIds: string[];
}

const SUGGESTIONS = [
  "Which of these should I take first?",
  "How do the top two courses differ?",
  "Which course is best for a beginner?",
];

// Render plain-text replies: "- " lines become a list, other lines paragraphs.
function ReplyText({ text }: { text: string }) {
  const blocks: JSX.Element[] = [];
  let bullets: string[] = [];

  const flushBullets = () => {
    if (bullets.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`}>
          {bullets.map((item, index) => (
            <li key={index}>{item}</li>
          ))}
        </ul>,
      );
      bullets = [];
    }
  };

  text.split("\n").forEach((line) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("- ")) {
      bullets.push(trimmed.slice(2));
      return;
    }
    flushBullets();
    if (trimmed) blocks.push(<p key={`p-${blocks.length}`}>{trimmed}</p>);
  });
  flushBullets();

  return <>{blocks}</>;
}

function FollowUpChat({ query, recommendedIds, relatedIds }: FollowUpChatProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (messages.length) endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, isSending]);

  const ask = async (question: string) => {
    const content = question.trim();
    if (!content || isSending) return;

    const history: ChatMessage[] = [...messages, { role: "user", content }];
    setMessages(history);
    setDraft("");
    setError(null);
    setIsSending(true);

    try {
      const { reply } = await sendChat({
        messages: history,
        query,
        recommended_ids: recommendedIds,
        related_ids: relatedIds,
      });
      setMessages([...history, { role: "assistant", content: reply }]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
      // Drop the unanswered question so the history stays user/assistant pairs.
      setMessages(messages);
      setDraft(content);
    } finally {
      setIsSending(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    ask(draft);
  };

  return (
    <section className="followup-chat" aria-label="Follow-up questions">
      <h3 className="section-heading">
        <i className="bi bi-chat-dots"></i> Ask a follow-up
      </h3>

      {messages.length === 0 && (
        <div className="chat-suggestions">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              className="query-chip"
              onClick={() => ask(suggestion)}
              disabled={isSending}
            >
              {suggestion}
            </button>
          ))}
        </div>
      )}

      {messages.length > 0 && (
        <div className="chat-log" aria-live="polite">
          {messages.map((message, index) => (
            <div key={index} className={`chat-message chat-message--${message.role}`}>
              {message.role === "assistant" ? (
                <ReplyText text={message.content} />
              ) : (
                <p>{message.content}</p>
              )}
            </div>
          ))}
          {isSending && (
            <div className="chat-message chat-message--assistant chat-message--pending">
              <span className="typing-dot"></span>
              <span className="typing-dot"></span>
              <span className="typing-dot"></span>
            </div>
          )}
          <div ref={endRef} />
        </div>
      )}

      {error && (
        <div className="alert alert-danger chat-error" role="alert">
          {error}
        </div>
      )}

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="e.g. Which course covers sensors in the most depth?"
          value={draft}
          maxLength={2000}
          onChange={(event) => setDraft(event.target.value)}
          disabled={isSending}
          aria-label="Your follow-up question"
        />
        <button type="submit" className="chat-send" disabled={isSending || !draft.trim()}>
          <i className="bi bi-send"></i>
          <span className="visually-hidden">Send</span>
        </button>
      </form>
    </section>
  );
}

export default FollowUpChat;
