"""Intelligent, sentiment-aware, multi-language response generator."""

from __future__ import annotations

from typing import Any

from nlp.intent_classifier import IntentResult
from nlp.sentiment import SentimentResult
from nlp.similarity import MatchResult

_TOPIC_TRANSLATIONS: dict[str, dict[str, str]] = {
    "Python Programming": {"ta": "பைத்தான் நிரலாக்கம் (Python)", "hi": "पायथन प्रोग्रामिंग (Python)"},
    "Machine Learning": {"ta": "இயந்திர கற்றல் (Machine Learning)", "hi": "मशीन लर्निंग (Machine Learning)"},
    "Deep Learning": {"ta": "ஆழ்ந்த கற்றல் (Deep Learning)", "hi": "डीप लर्निंग (Deep Learning)"},
    "Data Science": {"ta": "தரவு அறிவியல் (Data Science)", "hi": "डेटा साइंस (Data Science)"},
    "Natural Language Processing": {"ta": "இயற்கை மொழி செயலாக்கம் (NLP)", "hi": "नेचुरल लैंग्वेज प्रोसेसिंग (NLP)"},
    "Artificial Intelligence": {"ta": "செயற்கை நுண்ணறிவு (AI)", "hi": "आर्टिफिशियल इंटेलिजेंस (AI)"},
    "Internship & Career": {"ta": "பயிற்சி மற்றும் தொழில் (Internship)", "hi": "इंटर्नशिप और करियर (Internship)"},
}

_LOCALIZED_MESSAGES: dict[str, dict[str, str]] = {
    "greeting": {
        "en": (
            "Hello! I am your **Alcott AI Doubt Clarification Assistant** (Task AI-LT-006). "
            "I can clarify doubts across Python, Machine Learning, Deep Learning, Data Science, "
            "NLP, Artificial Intelligence, and Internship guidelines. What would you like to learn today?"
        ),
        "ta": (
            "வணக்கம்! நான் உங்கள் **Alcott AI சந்தேக விளக்க உதவியாளர்** (Task AI-LT-006). "
            "Python, Machine Learning, Deep Learning, Data Science, NLP, AI மற்றும் Internship தொடர்பான "
            "உங்கள் சந்தேகங்களை நான் தெளிவுபடுத்துவேன். இன்று என்ன கற்றுக்கொள்ள விரும்புகிறீர்கள்?"
        ),
        "hi": (
            "नमस्ते! मैं आपका **Alcott AI डाउट क्लैरिफिकेशन असिस्टेंट** हूँ (Task AI-LT-006)। "
            "मैं Python, Machine Learning, Deep Learning, Data Science, NLP, AI और Internship से जुड़े "
            "सवालों को स्पष्ट करने में आपकी मदद कर सकता हूँ। आज आप क्या सीखना चाहेंगे?"
        ),
    },
    "farewell": {
        "en": "Goodbye! Keep practicing and building great AI projects. Come back anytime you have a doubt!",
        "ta": "பிரியாவிடை! தொடர்ந்து பயிற்சி செய்யுங்கள். எப்போது சந்தேகம் வந்தாலும் மீண்டும் கேளுங்கள்!",
        "hi": "अलविदा! अभ्यास करते रहें और शानदार AI प्रोजेक्ट बनाते रहें। जब भी कोई सवाल हो, वापस आएं!",
    },
    "thanks": {
        "en": "You're very welcome! Let me know if you'd like an example, a simpler explanation, or have another doubt.",
        "ta": "மிக்க நன்றி! மேலும் எளிய விளக்கம், உதாரணம் அல்லது புதிய சந்தேகம் இருந்தால் கேளுங்கள்.",
        "hi": "आपका स्वागत है! अगर आप उदाहरण, सरल व्याख्या, या कोई नया प्रश्न पूछना चाहते हैं तो बताएं।",
    },
    "help": {
        "en": (
            "Here is how I can help you:\n"
            "• **Concept Doubts**: Ask about Python, ML, Deep Learning, Data Science, NLP, AI, or Internship tasks.\n"
            "• **Follow-up Questions**: Say *'Can you explain that again?'*, *'Give me an example'*, or *'Tell me more'*.\n"
            "• **Multi-language Support**: Switch between English, Tamil (தமிழ்), and Hindi (हिन्दी)."
        ),
        "ta": (
            "நான் உங்களுக்கு உதவும் வழிகள்:\n"
            "• **பாட சந்தேகங்கள்**: Python, ML, Deep Learning, Data Science, NLP, AI மற்றும் Internship கேள்விகள்.\n"
            "• **தொடர் கேள்விகள்**: *'மீண்டும் விளக்குங்கள்'* அல்லது *'உதாரணம் கொடுங்கள்'* எனக் கேட்கலாம்.\n"
            "• **பல மொழி ஆதரவு**: English, தமிழ், हिन्दी ஆகிய மொழிகளில் பயன்படுத்தலாம்."
        ),
        "hi": (
            "मैं आपकी इस तरह मदद कर सकता हूँ:\n"
            "• **कॉन्सेप्ट डाउट्स**: Python, ML, Deep Learning, Data Science, NLP, AI और Internship से जुड़े प्रश्न पूछें।\n"
            "• **फॉलो-अप प्रश्न**: *'फिर से समझाओ'*, *'उदाहरण दो'*, या *'और विस्तार से बताओ'* पूछें।\n"
            "• **बहु-भाषी सहायता**: English, தமிழ், और हिन्दी में संवाद करें।"
        ),
    },
    "negative_prefix": {
        "en": "No worries at all—this concept trips up many learners at first! Let's break it down clearly:\n\n",
        "ta": "கவலைப்பட வேண்டாம்—முதலில் இது சற்று கடினமாகத் தோன்றலாம்! எளிமையாகப் பார்ப்போம்:\n\n",
        "hi": "बिल्कुल चिंता न करें—शुरुआत में यह विषय थोड़ा कठिन लग सकता है! आइए इसे आसान भाषा में समझते हैं:\n\n",
    },
    "positive_prefix": {
        "en": "Great enthusiasm! Here is the answer to your question:\n\n",
        "ta": "மிகச்சிறந்த ஆர்வம்! உங்கள் கேள்விக்கான தெளிவான பதில் இதோ:\n\n",
        "hi": "बहुत बढ़िया उत्साह! आपके प्रश्न का स्पष्ट उत्तर यहाँ है:\n\n",
    },
    "fallback": {
        "en": (
            "I couldn't find a confident match for **\"{query}\"** in my current knowledge base "
            "(similarity score was below my verification threshold, so I'd rather be honest than guess).\n\n"
            "I currently specialize in **Python Programming, Machine Learning, Deep Learning, Data Science, "
            "Natural Language Processing, Artificial Intelligence, and Internship Guidelines**. "
            "Try one of the suggested questions below or rephrase your doubt!"
        ),
        "ta": (
            "**\"{query}\"** என்ற கேள்விக்கு என் அறிவுத் தளத்தில் போதுமான துல்லியமான பதில் கிடைக்கவில்லை "
            "(தவறான தகவலைக் கொடுப்பதை விட நேர்மையாகத் தெரிவிப்பது சிறந்தது).\n\n"
            "நான் **Python, Machine Learning, Deep Learning, Data Science, NLP, AI மற்றும் Internship** "
            "தலைப்புகளில் உதவ முடியும். கீழே உள்ள பரிந்துரைக்கப்பட்ட கேள்விகளில் ஒன்றை முயற்சிக்கவும்!"
        ),
        "hi": (
            "मुझे अपने नॉलेज बेस में **\"{query}\"** के लिए पर्याप्त सटीक उत्तर नहीं मिला "
            "(अंदाज़ा लगाने के बजाय सही जानकारी देना बेहतर है)।\n\n"
            "मैं **Python, Machine Learning, Deep Learning, Data Science, NLP, AI और Internship** "
            "विषयों में आपकी मदद कर सकता हूँ। कृपया नीचे दिए गए सुझाए गए प्रश्नों में से एक चुनें या अपना प्रश्न दूसरे शब्दों में पूछें!"
        ),
    },
}


class ResponseGenerator:
    """Formats structured, educational, localized answers from NLP pipeline outputs."""

    @staticmethod
    def _sentiment_prefix(sentiment: SentimentResult, language: str, intent: str) -> str:
        if intent in {"greeting", "farewell", "thanks", "help"}:
            return ""
        if sentiment.label == "negative":
            return _LOCALIZED_MESSAGES["negative_prefix"].get(language, "")
        if sentiment.label == "positive" and intent == "ask_doubt":
            return _LOCALIZED_MESSAGES["positive_prefix"].get(language, "")
        return ""

    @staticmethod
    def _localized_topic_badge(topic: str, language: str) -> str:
        if language in {"ta", "hi"} and topic in _TOPIC_TRANSLATIONS:
            return _TOPIC_TRANSLATIONS[topic][language]
        return topic

    def generate_conversational(
        self,
        intent: IntentResult,
        language: str,
        suggested_questions: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Generate response for greetings, farewells, thanks, and help."""
        key = intent.intent if intent.intent in _LOCALIZED_MESSAGES else "help"
        text = _LOCALIZED_MESSAGES[key].get(language, _LOCALIZED_MESSAGES[key]["en"])
        return {
            "reply": text,
            "topic": "General Assistant",
            "confidence": intent.confidence,
            "matched_question": None,
            "example": None,
            "is_fallback": False,
            "is_followup": False,
            "suggestions": [item["question"] for item in suggested_questions[:4]],
        }

    def generate_followup(
        self,
        intent: IntentResult,
        last_faq: dict[str, Any],
        related_faqs: list[dict[str, Any]],
        sentiment: SentimentResult,
        language: str,
    ) -> dict[str, Any]:
        """Generate contextual follow-up response (repeat/simplify, example, or elaborate)."""
        topic = last_faq["topic"]
        topic_label = self._localized_topic_badge(topic, language)
        prefix = self._sentiment_prefix(sentiment, language, intent.intent)

        if intent.intent == "followup_repeat":
            simple = last_faq.get("simple_answer") or last_faq["answer"]
            header = {
                "en": f"Sure! Here is a simpler explanation of **{last_faq['question']}** ({topic_label}):\n\n",
                "ta": f"நிச்சயமாக! **{last_faq['question']}** ({topic_label}) பற்றிய எளிய விளக்கம்:\n\n",
                "hi": f"ज़रूर! **{last_faq['question']}** ({topic_label}) की सरल व्याख्या यहाँ है:\n\n",
            }.get(language, "")
            reply = f"{prefix}{header}{simple}"
            example = last_faq.get("example")
        elif intent.intent == "followup_example":
            example = last_faq.get("example") or "No code snippet attached, apply this concept directly in your Python/ML workflow."
            header = {
                "en": f"Here is a practical example for **{last_faq['question']}** ({topic_label}):\n\n",
                "ta": f"**{last_faq['question']}** ({topic_label}) என்பதற்கான நடைமுறை உதாரணம்:\n\n",
                "hi": f"**{last_faq['question']}** ({topic_label}) के लिए एक व्यावहारिक उदाहरण:\n\n",
            }.get(language, "")
            reply = f"{prefix}{header}{last_faq.get('simple_answer', '')}"
        else:  # followup_more
            related_lines = [
                f"• {item['question']}" for item in related_faqs if item["id"] != last_faq["id"]
            ][:3]
            extra = (
                "\n\nRelated concepts you can explore next:\n" + "\n".join(related_lines)
                if related_lines
                else ""
            )
            header = {
                "en": f"Going deeper into **{last_faq['question']}** ({topic_label}):\n\n",
                "ta": f"**{last_faq['question']}** ({topic_label}) பற்றிய விரிவான விளக்கம்:\n\n",
                "hi": f"**{last_faq['question']}** ({topic_label}) के बारे में अधिक जानकारी:\n\n",
            }.get(language, "")
            reply = f"{prefix}{header}{last_faq['answer']}{extra}"
            example = last_faq.get("example")

        next_suggestions = [item["question"] for item in related_faqs if item["id"] != last_faq["id"]][:3]
        return {
            "reply": reply,
            "topic": topic,
            "confidence": max(0.88, intent.confidence),
            "matched_question": last_faq["question"],
            "matched_faq_id": last_faq["id"],
            "example": example,
            "is_fallback": False,
            "is_followup": True,
            "suggestions": next_suggestions,
        }

    def generate_kb_answer(
        self,
        match: MatchResult,
        related_faqs: list[dict[str, Any]],
        sentiment: SentimentResult,
        intent: IntentResult,
        language: str,
        is_followup: bool = False,
    ) -> dict[str, Any]:
        """Format a verified knowledge base match."""
        faq = match.faq
        topic = faq["topic"]
        topic_label = self._localized_topic_badge(topic, language)
        prefix = self._sentiment_prefix(sentiment, language, intent.intent)

        lang_intro = ""
        if language == "ta":
            lang_intro = f"**தலைப்பு:** {topic_label}\n**பதில்:** "
        elif language == "hi":
            lang_intro = f"**विषय:** {topic_label}\n**उत्तर:** "

        reply = f"{prefix}{lang_intro}{faq['answer']}"
        suggestions = [item["question"] for item in related_faqs if item["id"] != faq["id"]][:3]

        return {
            "reply": reply,
            "topic": topic,
            "confidence": match.confidence,
            "matched_question": faq["question"],
            "matched_faq_id": faq["id"],
            "example": faq.get("example"),
            "is_fallback": False,
            "is_followup": is_followup,
            "suggestions": suggestions,
        }

    def generate_fallback(
        self,
        query: str,
        best_confidence: float,
        suggested_questions: list[dict[str, str]],
        sentiment: SentimentResult,
        language: str,
    ) -> dict[str, Any]:
        """Return a helpful, honest fallback response for out-of-scope questions."""
        template = _LOCALIZED_MESSAGES["fallback"].get(language, _LOCALIZED_MESSAGES["fallback"]["en"])
        prefix = self._sentiment_prefix(sentiment, language, "fallback")
        reply = f"{prefix}{template.format(query=query.strip())}"

        return {
            "reply": reply,
            "topic": "Unknown",
            "confidence": round(best_confidence, 4),
            "matched_question": None,
            "matched_faq_id": None,
            "example": None,
            "is_fallback": True,
            "is_followup": False,
            "suggestions": [item["question"] for item in suggested_questions[:4]],
        }
