import React from "react";
import {
  Bot,
  Brain,
  Code2,
  Cpu,
  Database,
  GraduationCap,
  Languages,
  Sparkles,
} from "lucide-react";

const TOPIC_ICONS = {
  "Python Programming": Code2,
  "Machine Learning": Brain,
  "Deep Learning": Cpu,
  "Data Science": Database,
  "Natural Language Processing": Languages,
  "Artificial Intelligence": Sparkles,
  "Internship & Career": GraduationCap,
};

const DEFAULT_PROMPTS = [
  { topic: "Python Programming", question: "What is Python?" },
  { topic: "Python Programming", question: "Explain Python data types." },
  { topic: "Machine Learning", question: "What is supervised learning?" },
  { topic: "Deep Learning", question: "What is a neural network?" },
  { topic: "Natural Language Processing", question: "What is tokenization?" },
  { topic: "Data Science", question: "What is EDA?" },
  { topic: "Internship & Career", question: "Is this internship free?" },
  { topic: "Artificial Intelligence", question: "What are AI Hallucinations and RAG?" },
];

export default function WelcomeView({ suggestedQuestions, onSelectPrompt }) {
  const prompts = suggestedQuestions?.length ? suggestedQuestions : DEFAULT_PROMPTS;

  return (
    <div className="welcome-container animate-in">
      <div className="welcome-hero">
        <div className="welcome-badge">
          <Bot size={16} />
          <span>NLP-Powered Doubt Clarification · Task AI-LT-006</span>
        </div>
        <h1>How can I clarify your AI & Data Science doubts today?</h1>
        <p>
          Powered by NLTK preprocessing, Scikit-learn TF-IDF vectorization, Cosine Similarity
          matching, multi-turn follow-up context, sentiment awareness, and English / Tamil / Hindi support.
        </p>
      </div>

      <div className="prompt-grid">
        {prompts.map((item) => {
          const Icon = TOPIC_ICONS[item.topic] || Sparkles;
          return (
            <button
              key={item.question}
              className="prompt-card"
              onClick={() => onSelectPrompt(item.question)}
            >
              <div className="prompt-card-top">
                <span className="prompt-topic-badge">
                  <Icon size={14} />
                  {item.topic}
                </span>
              </div>
              <div className="prompt-card-question">{item.question}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
