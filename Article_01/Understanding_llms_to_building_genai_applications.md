# From Understanding LLMs to Building Generative AI Applications: A Practical Guide to Prompt Engineering

*An intuitive journey from the foundations of AI and Large Language Models to a working, provider-independent Generative AI application.*

**By Anurup Majumder**  
*Estimated reading time: 15–18 minutes*

---

## Introduction: What really happens when you press Enter?

Millions of people use ChatGPT and other AI assistants every day. We ask them to explain concepts, write code, summarize documents, generate images, and help us make decisions. The results can feel almost magical.

But what actually happens after we press **Enter**?

And, more importantly, how do we move beyond using these tools to building applications that use them effectively?

The answer starts with understanding the technology behind modern Generative AI—and then learning how to communicate with it.

In this guide, we'll connect two parts of the journey:

1. **Understand the foundations:** AI, Machine Learning, Deep Learning, Transformers, and Large Language Models (LLMs).
2. **Put the foundations to work:** Build a practical LLM-powered application and improve its output through Prompt Engineering.

We'll use Python for the implementation. The underlying ideas are language-agnostic; other languages mainly differ in their SDKs, libraries, and syntax.

> **A note for non-developers:** You don't need to understand every line of code. Treat the code as a window into how an application uses an LLM, and focus on the concepts and design choices.

[IMAGE PLACEHOLDER 1 — HERO GRAPHIC]  
*Idea: A clean visual journey from “AI” → “Machine Learning” → “Deep Learning” → “Transformers” → “LLMs” → “Generative AI Applications”. Use a simple horizontal flow, with one-line explanations and a consistent visual style.*

---

## Part 1 — Understand the technology behind LLMs

### 1. Artificial Intelligence and Machine Learning

**Artificial Intelligence (AI)** is the field of computer science focused on building systems that can perform tasks that normally require human intelligence, such as reasoning, learning, problem-solving, language understanding, and decision-making.

One important branch of AI is **Machine Learning (ML)**.

Instead of writing explicit rules for every possible situation, Machine Learning allows a system to learn patterns from data. Once trained, the model applies those learned patterns to make predictions or decisions about previously unseen data.

Think about an email spam filter. Rather than manually writing a rule for every suspicious email, we can train a model using examples labelled *spam* and *not spam*. The model learns patterns that help it classify new emails.

Two broad learning approaches are especially useful to recognize:

- **Supervised learning:** The model learns from labelled examples—data for which the expected answer is known.
- **Unsupervised learning:** The model looks for patterns or groups in data that does not have predefined labels.

Within supervised learning, common problem types include:

- **Classification:** Predicting a category, such as *Spam vs. Not Spam* or *Fraud vs. Legitimate*.
- **Regression:** Predicting a continuous numerical value, such as a house price or electricity consumption.

Machine Learning draws on mathematical foundations such as probability, statistics, linear algebra, calculus, and optimization. There are many algorithms and techniques, but the key idea for our journey is simple: **models learn patterns from data and use those patterns on new inputs.**

[IMAGE PLACEHOLDER 2 — HOW MACHINE LEARNING LEARNS]  
*Idea: Recreate a three-stage diagram: Training Data → Learning / Model Training → Prediction on New Data. Show labelled examples for supervised learning and a new, unseen example being classified.*

### 2. Why Deep Learning became important

Traditional Machine Learning algorithms can work exceptionally well with structured data. But as datasets grew larger and problems became more complex, manually designing useful features became increasingly difficult.

Consider tasks such as:

- Processing millions of sensor readings from IoT devices.
- Image classification and object detection.
- Speech recognition.
- Natural Language Processing (NLP).
- Time-series forecasting.
- Video understanding.

For these problems, researchers needed models that could learn increasingly complex representations directly from data, rather than depending so heavily on handcrafted features.

This led to the growth of **Deep Learning**.

**Deep Learning is a specialized branch of Machine Learning that uses Artificial Neural Networks (ANNs) with multiple hidden layers to learn increasingly complex patterns from data.**

Different neural network architectures became useful for different kinds of data:

| Architecture | Common application |
|---|---|
| ANN (Artificial Neural Network) | Structured or tabular data |
| CNN (Convolutional Neural Network) | Images and computer vision |
| RNN (Recurrent Neural Network) | Sequential data, such as text, speech, and time series |

These architectures helped advance the field, including the development of models for language and other sequential data.

[IMAGE PLACEHOLDER 3 — NEURAL NETWORK ARCHITECTURES]  
*Idea: A three-panel comparison showing an ANN processing a table, a CNN processing an image, and an RNN processing a sequence of words or time-series values.*

### 3. From sequence models to Transformers

Language is sequential: the order of words matters. Earlier sequence-modeling approaches, including Recurrent Neural Networks (RNNs), were designed to process information in sequence.

As researchers worked on increasingly complex language tasks, the limitations of earlier approaches encouraged the development of new architectures.

The **Transformer** architecture became a major milestone. It provides the foundation for many modern Large Language Models and changed how models process relationships between tokens in a sequence.

You don't need to understand the mathematics of Transformers to follow the rest of this guide. For now, remember this connection:

**AI → Machine Learning → Deep Learning → Neural Network Architectures → Transformers → Modern LLMs**

[IMAGE PLACEHOLDER 4 — EVOLUTION OF LANGUAGE MODELS]  
*Idea: A timeline showing the progression from traditional sequence models and RNNs to Transformers and modern LLMs. Add a short “what changed?” note under each milestone. Keep the diagram conceptual rather than turning it into a dense history lesson.*

### 4. So, what exactly is an LLM?

A **Large Language Model (LLM)** is a type of Generative AI model built on the Transformer architecture and trained on very large amounts of text. By learning patterns, grammar, context, and relationships in language, it can generate and work with human-like text.

LLMs can support tasks such as:

- Question answering.
- Summarization.
- Translation.
- Reasoning and problem-solving.
- Code generation.

However, a few distinctions are worth making.

#### Are LLMs the only type of Generative AI?

No. LLMs are one category of Generative AI models, focused primarily on language. Generative AI also includes models that work with other types of data and modalities, including:

- Text → Image.
- Text → Speech.
- Speech → Text.
- Speech → Speech.
- Text → Video.
- Image → Image.
- Image → Video.

Some of these systems may also use Transformer-based techniques, but that does not automatically make them Large Language Models.

#### Are GPT and LLM the same?

Not exactly. **LLM** is a broad category of models. **GPT** is the name OpenAI uses for its family of models. Models such as GPT, Gemini, Claude, and Llama come from different organizations, but they share some broad ideas and techniques.

#### Are GPT and ChatGPT the same?

No. Think of the distinction this way:

- **GPT** is an underlying model family.
- **ChatGPT** is an application that uses models and additional product capabilities to provide a conversational experience.

A useful analogy: GPT is the engine; ChatGPT is the car built around an engine.

[IMAGE PLACEHOLDER 5 — MODEL, PRODUCT, AND MODALITY]  
*Idea: A simple visual that distinguishes “LLM” as a model category, “GPT” as a model family, and “ChatGPT” as an application. Add a small row of icons for text, image, audio, and video generation.*

### 5. Is an LLM generating text—or just predicting?

At its core, an LLM generates text by repeatedly predicting the next **token** based on the tokens that came before it.

A token can be a whole word, part of a word, or another unit of text. For an intuitive explanation, you can think of it as a piece of text.

Imagine giving a model this prompt:

> Tell me a joke about programmers.

The model processes the prompt, estimates which token could come next, selects one according to its generation strategy, and repeats the process. One token at a time, it builds a response.

This is why the phrase **next-token prediction** is so important when explaining how LLMs generate text.

[IMAGE PLACEHOLDER 6 — NEXT-TOKEN PREDICTION]  
*Idea: Show a prompt followed by a sequence of generated tokens appearing one at a time. Illustrate that each next-token choice is conditioned on the prompt and tokens already generated. Avoid implying that the model simply retrieves a finished sentence.*

### 6. Does an LLM actually know facts?

Not in the same way a person does, and not necessarily in the way a traditional database stores facts.

An LLM generates responses based on patterns learned during training and the context available to it. As a result, it can sometimes produce:

- **Incorrect information:** A response may sound confident but be wrong.
- **Outdated information:** The model may not know about events after its training or knowledge boundary.
- **Fabricated information (hallucinations):** The model may generate details that are not supported by reliable evidence.

This is an important practical lesson: **fluent language is not proof of factual accuracy.**

Modern AI applications can reduce reliance on a model's training knowledge by connecting it to external information and systems. Common techniques include:

- **Retrieval-Augmented Generation (RAG):** Retrieve relevant information from a knowledge source and provide it to the model as context.
- **Grounding:** Base a response on specified, trusted information.
- **Tool calling:** Allow the model to request actions from external tools, such as querying a database or invoking an API.
- **Web search:** Retrieve information from online sources when the task requires it.

These techniques help applications provide information that is more relevant to the task and, where appropriate, more current and verifiable. They do not remove the need to evaluate the result.

### 7. Can we control how an LLM chooses the next token?

After assigning probabilities to possible next tokens, a model uses a generation or sampling strategy to select what comes next.

Some commonly discussed controls are:

- **Temperature:** Influences the randomness of token selection. Lower values generally produce more predictable output; higher values can encourage more varied output.
- **Top-k sampling:** Restricts selection to the *k* most probable candidate tokens.
- **Top-p (nucleus) sampling:** Selects from the smallest set of candidate tokens whose cumulative probability reaches the specified *p* threshold.

These settings can influence the style and variability of generated responses. However, availability differs between models and APIs. Some modern models do not expose all these parameters, or recommend using prompting and model-specific controls instead.

**The takeaway:** Understanding how an LLM works helps us use it more thoughtfully. But to build a useful application, we need more than a model—we need to design how the model receives instructions, context, and input.

---

## Part 2 — Build a Generative AI application

### 8. A practical problem: Turn café reviews into useful actions

Imagine that you own a café. Customers leave reviews about the coffee, food, service, ambience, cleanliness, and overall experience.

Reading every review manually may be manageable at first. But as the number of reviews grows, identifying recurring problems and deciding what to improve becomes harder.

A simple positive-or-negative sentiment label is not enough. The café owner needs actionable insights:

- Are customers waiting too long to place orders?
- Is the kitchen struggling during lunch?
- Are drinks being prepared consistently?
- Are tables or washrooms clean?
- Is the music too loud?
- Are customers concerned about prices?

This is a good use case for an LLM. We can ask it to analyze customer reviews, identify recurring themes, and produce recommendations that the café owner can act on.

We'll use the same ten sample reviews throughout the implementation and prompt-engineering journey.

### The sample reviews

1. “The coffee was excellent and the pastries were fresh. However, it took almost 20 minutes for someone to take our order. The staff apologized, but the service definitely needs to be faster.”
2. “Loved the ambience! It’s a perfect place to work with free Wi-Fi and comfortable seating. I’ll definitely be coming back.”
3. “The cappuccino was average, and my sandwich arrived cold. The staff was friendly, but the kitchen seemed overwhelmed during lunch hours.”
4. “Amazing desserts! The chocolate brownie is a must-try. The only downside was that finding a table during the evening was difficult.”
5. “The café was clean, the staff greeted us with a smile, and our order arrived quickly. One of the best customer experiences I’ve had.”
6. “The coffee tasted burnt and the music was so loud that we couldn’t have a conversation. I expected much better.”
7. “Great variety of beverages, but the prices are slightly higher than nearby cafés. Everything else was excellent.”
8. “I ordered a latte with almond milk, but I received regular milk instead. Thankfully, the staff replaced it immediately without any hassle.”
9. “The food was delicious, but the washroom wasn’t clean. Small details like cleanliness make a big difference.”
10. “Visited on a Sunday afternoon. There was a long queue, but once we got seated, the food and coffee were fantastic. It would help if there were more staff during weekends.”

[IMAGE PLACEHOLDER 7 — FROM REVIEWS TO ACTIONABLE INSIGHTS]  
*Idea: Show customer reviews flowing into an LLM analysis step, then emerging as grouped themes and prioritized recommendations: service speed, staffing, food quality, beverage consistency, order accuracy, seating, ambience, cleanliness, and value.*

### 9. Connect to an LLM provider

We'll implement the same core task with three options:

1. OpenAI's GPT models.
2. Google's Gemini models.
3. Ollama, which lets us run supported models locally.

The goal is not to prove that one provider is always better. It is to see that different providers have different SDKs, APIs, model names, and implementation patterns—even when the application task stays the same.

#### Option A: OpenAI

Create an API key through the OpenAI platform and store it securely. For local development, a `.env` file is a common option:

```env
OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
```

A simplified implementation looks like this:

```python
import os
from openai import OpenAI

def find_action_items(reviews: list[str]) -> str:
    """Extract actionable recommendations from customer reviews."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    merged_reviews = "\n".join(reviews)
    prompt = f"""
    Analyze the following customer reviews and summarize the key
    action items for the café owner.

    Customer reviews:
    {merged_reviews}
    """

    response = client.responses.create(
        model="YOUR_OPENAI_MODEL",
        input=prompt
    )
    return response.output_text
```

The model can produce a useful summary, such as recommendations to improve peak-hour staffing, reduce order delays, standardize coffee preparation, improve order accuracy, and monitor restroom cleanliness.

#### Option B: Google Gemini

Create an API key through Google AI Studio and store it separately:

```env
GEMINI_API_KEY=<YOUR_GEMINI_API_KEY>
```

A simplified implementation using the Gemini SDK follows the same basic pattern:

```python
import os
from google import genai

def find_action_items(reviews: list[str]) -> str:
    """Extract actionable recommendations from customer reviews."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    merged_reviews = "\n".join(reviews)
    prompt = f"""
    Analyze the following customer reviews and summarize the key
    action items for the café owner.

    Customer reviews:
    {merged_reviews}
    """

    response = client.models.generate_content(
        model="YOUR_GEMINI_MODEL",
        contents=prompt
    )
    return response.text
```

The response may be similar in substance to the OpenAI result, but it will not necessarily be identical. Different models can interpret instructions and generate wording differently.

#### Option C: Ollama for local models

If you want to experiment with locally running models, Ollama is another option.

A typical setup involves:

1. Download and install Ollama for your operating system.
2. Pull a model supported by your machine.
3. Confirm that the Ollama service is running.
4. Connect your application to the local Ollama instance.

For example, after installing Ollama, you can pull a model from the terminal:

```bash
ollama pull qwen3:14b
```

A simplified Python example using the Ollama client:

```python
import ollama

def find_action_items(reviews: list[str]) -> str:
    """Extract actionable recommendations from customer reviews."""
    merged_reviews = "\n".join(reviews)
    prompt = f"""
    Analyze the following customer reviews and summarize the key
    action items for the café owner.

    Customer reviews:
    {merged_reviews}
    """

    response = ollama.chat(
        model="YOUR_LOCAL_MODEL",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"]
```

Local execution can be useful for experimentation and for workloads where local processing is important. The model you choose must fit your available hardware, and its output quality may differ from hosted models.

> **Implementation note:** Model names, SDK interfaces, and API behavior change over time. Use the current documentation for your chosen provider, and keep API keys out of source control. The snippets above illustrate the integration pattern; they are not a promise that every model name or SDK call will remain current.

### 10. The challenge: Different providers, different code

We now have three implementations of the same business function. But each uses a different SDK, API, and coding pattern.

As the application grows, maintaining separate provider-specific implementations can make the code harder to manage. Switching providers may require changes in multiple places—even though the business task has not changed.

Wouldn't it be better if the application logic stayed the same and we could switch models through configuration?

That's where an abstraction layer can help.

### 11. Make the application provider-independent with LangChain

A framework such as **LangChain** provides a common interface for working with different model providers.

Instead of writing separate business logic for every provider, we can initialize a model based on configuration and keep the review-analysis function largely unchanged.

A simplified example:

```python
from langchain.chat_models import init_chat_model

def find_action_items(
    reviews: list[str],
    model_name: str,
    model_provider: str,
    model_api_key: str | None = None
) -> str:
    """Extract actionable recommendations using a configurable model."""

    llm = init_chat_model(
        model=model_name,
        model_provider=model_provider,
        api_key=model_api_key
    )

    merged_reviews = "\n".join(reviews)
    prompt = f"""
    Analyze the following customer reviews and summarize the key
    action items for the café owner.

    Customer reviews:
    {merged_reviews}
    """

    response = llm.invoke(prompt)
    return response.content
```

The exact imports and configuration options depend on the LangChain version and provider integration you install. The important design idea is the abstraction: **keep business logic separate from provider-specific setup.**

This makes it easier to experiment with models, compare their outputs, and migrate between providers without rewriting the entire application.

[IMAGE PLACEHOLDER 8 — PROVIDER-AGNOSTIC ARCHITECTURE]  
*Idea: Show one application function connected to a common model interface, which can route to OpenAI, Gemini, or a locally running Ollama model. Highlight that the business logic remains unchanged while provider configuration changes.*

---

## Part 3 — Improve the results with Prompt Engineering

### 12. Why the prompt matters

So far, we've asked the model to analyze reviews and summarize action items. But a broad instruction leaves many decisions open:

- What role should the model take?
- What business objective should it optimize for?
- What information can it use?
- How many recommendations should it return?
- What should the output look like?

A prompt is more than a question. It is the interface through which we communicate the task, context, constraints, and expected result to the model.

Let's improve our prompt step by step.

### 13. Separate the System Prompt and User Prompt

When everything is placed in one large prompt, it becomes harder to separate the model's behavior and instructions from the actual input.

A useful first step is to separate the two:

- **System Prompt:** Defines the model's role, behavior, and general instructions.
- **User Prompt:** Supplies the task-specific request and input.

For example:

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(
        content="Analyze customer reviews and summarize key action items."
    ),
    HumanMessage(
        content=f"Consider the following reviews:\n{merged_reviews}"
    )
]

response = llm.invoke(messages)
```

This separation makes prompts easier to maintain and evolve. We can improve the system instructions without changing how the application passes the customer reviews.

### 14. Role Prompting: Tell the model who it should be

Our system prompt currently says:

> Analyze customer reviews and summarize key action items.

But from whose perspective should the model analyze the reviews?

It could respond like a customer, a café owner, a general assistant, or a business analyst. Those perspectives may produce different recommendations.

**Role Prompting** gives the model a specific identity or area of expertise before assigning the task.

For example:

> You are an experienced business analyst specializing in customer experience. Analyze the following customer reviews and identify actionable recommendations that can help the café owner improve customer satisfaction and business operations.

By defining the role, we give the model a clearer perspective and encourage more relevant, consistent responses.

[IMAGE PLACEHOLDER 9 — ROLE PROMPTING]  
*Idea: Compare the same review analyzed by a generic assistant and by a customer-experience business analyst. Show how the second perspective leads to more operationally useful recommendations.*

### 15. Context Setting: Explain why the task matters

A role tells the model *who* it should be. Context explains *why* it is performing the task and what success looks like.

Our café might be a small independent business with limited resources. It may need practical improvements that can be implemented quickly, rather than expensive long-term recommendations.

Without this context, the model may suggest ideas that are technically reasonable but unsuitable for the business.

We can improve the system prompt:

> You are an experienced business analyst specializing in customer experience. You are helping the owner of a small independent café improve customer satisfaction and business operations. Analyze the customer reviews and identify actionable recommendations that can be implemented with minimal cost and effort. Prioritize improvements that are likely to have the greatest impact on customer satisfaction. Base your analysis only on the information provided.

Context can include:

- Background information about the business.
- The objective of the task.
- The intended audience.
- Practical constraints.
- What a successful response should achieve.

The more relevant context we provide, the less the model needs to guess.

### 16. Zero-shot, One-shot, and Few-shot Prompting: Show what good looks like

Even after defining the role and context, the model may not fully understand the exact style of answer we expect.

Examples can help.

- **Zero-shot prompting:** Give the model instructions without providing an example.
- **One-shot prompting:** Provide one example of the expected input and output.
- **Few-shot prompting:** Provide a small number of examples to demonstrate the desired pattern.

For our café use case, we could provide examples such as:

**Example 1**

Customer review:

> The coffee tasted great, but the café was crowded.

Expected direction:

> Identify crowding as an operational issue. Do not invent a specific cause or recommend an expensive solution without evidence.

**Example 2**

Customer review:

> The staff were very friendly, but my order took 20 minutes.

Expected direction:

> Preserve the positive feedback about staff while identifying order delays as an area for improvement.

Examples help the model understand the expected interpretation and output style. Zero-shot or one-shot prompting may be sufficient for simpler tasks; few-shot prompting can be useful when the desired pattern is more specific.

[IMAGE PLACEHOLDER 10 — ZERO-SHOT VS ONE-SHOT VS FEW-SHOT]  
*Idea: Three compact cards. Zero-shot shows instructions only; one-shot shows one input/output example; few-shot shows multiple examples. Emphasize that examples demonstrate the expected pattern.*

### 17. Constraints: Define the boundaries

A model can produce a long response, make assumptions, include unsupported recommendations, or return more items than the application needs.

**Constraints** define the boundaries the model must follow.

For our café analysis, we can add:

```text
Constraints:
- Base your analysis only on the information provided.
- Do not make assumptions or invent facts.
- If there are no actionable items, return an empty list.
- Return at most five actionable recommendations.
- Prioritize recommendations by business impact.
- If there is insufficient information, explicitly state that instead of guessing.
- Keep the response concise and professional.
```

These rules make the expected behavior clearer and reduce unnecessary variation.

A useful principle is to make constraints explicit rather than expecting the model to infer them.

### 18. Delimiters: Separate instructions from user input

Our prompt now contains role, context, examples, and constraints. But there is another issue: the model needs to distinguish our instructions from the actual customer reviews.

This becomes especially important when the input is long or contains text that looks like instructions.

**Delimiters** create a clear boundary between instructions and input. XML-style tags are one readable option:

```text
Analyze the following customer reviews.

<customer_reviews>
{merged_reviews}
</customer_reviews>
```

The tags make it easier to identify which part of the prompt contains the customer-provided content.

Delimiters improve organization and reduce ambiguity. They are not, by themselves, a security boundary: applications should still treat user-provided content as untrusted input and apply appropriate safeguards.

### 19. Output Formatting: Specify the response structure

Even when a model understands the task, it may present the result as paragraphs, bullets, or a mixture of formats.

That can be inconvenient if another part of the application needs to process the response.

**Output Formatting** tells the model how to structure its answer.

For example:

```text
Output Format:
Return a JSON list of actionable items and do not include anything else.
```

You can request formats such as:

- JSON for programmatic processing.
- Markdown for human-readable reports.
- XML for structured, tagged content.
- Tables for side-by-side comparisons.

The right format depends on what consumes the response. If an application needs to process the result, a clearly defined structured format is usually more useful than free-form prose.

### 20. Chain-of-Thought and ReAct: When the task becomes more complex

The techniques we've covered improve the clarity of instructions, context, and output. For many business tasks, that may be enough.

Some tasks, however, require multi-step reasoning or interaction with external systems.

Two commonly discussed approaches are:

**Chain-of-Thought (CoT)** encourages a model to work through intermediate reasoning steps for tasks that involve multiple steps, such as mathematical problems, planning, or complex analysis. In applications, focus on requesting useful answers, concise justifications, or verifiable intermediate results rather than depending on access to a model's private internal reasoning.

**ReAct (Reason + Act)** combines reasoning with actions. A model can decide that it needs information from a tool—such as a database, API, or knowledge base—request that action, use the returned information, and continue toward a response.

For our café review example, these techniques are generally unnecessary. The model can analyze the supplied reviews directly.

But consider a more advanced request:

> Analyze the latest customer feedback, compare it with last month's feedback, check current staffing schedules, and recommend operational changes.

Now the application may need to retrieve historical data and query another system. A tool-using approach becomes more relevant.

Use the simplest technique that meets the requirement. More elaborate prompting or tool workflows are not automatically better.

[IMAGE PLACEHOLDER 11 — REACT TOOL-USE LOOP]  
*Idea: Show a simple cycle: User Request → Model Determines a Tool Is Needed → Tool Call → Tool Result → Model Produces Response. Use a database or API as the example tool.*

### 21. Structured Output with LangChain and Pydantic

We've guided the model toward a more useful response. But if the application needs to consume the result, plain text can still be inconvenient.

LangChain supports structured output using a schema. With a Pydantic model, we can describe the shape of the response and ask the model integration to return data that conforms to it.

For example:

```python
from pydantic import BaseModel, Field

class ReviewAnalysis(BaseModel):
    """Structured recommendations returned by the model."""

    action_items: list[str] = Field(
        description="Prioritized actionable recommendations for the café owner."
    )
```

We can then use structured output:

```python
def find_action_items(
    reviews: list[str],
    model_name: str,
    model_provider: str,
    model_api_key: str | None = None
) -> ReviewAnalysis:
    llm = init_chat_model(
        model=model_name,
        model_provider=model_provider,
        api_key=model_api_key
    )

    structured_llm = llm.with_structured_output(ReviewAnalysis)
    merged_reviews = "\n".join(reviews)

    messages = [
        SystemMessage(content=get_system_prompt()),
        HumanMessage(
            content=(
                "Analyze the following customer reviews:\n"
                f"<customer_reviews>\n{merged_reviews}\n</customer_reviews>"
            )
        )
    ]

    return structured_llm.invoke(messages)
```

The exact structured-output behavior depends on the model, provider integration, and framework version. Always validate returned data and handle errors in production.

The key benefit is that the application receives a typed object with a predictable shape, rather than having to manually extract information from an arbitrary text response.

For example, the result can be represented as:

```json
{
  "action_items": [
    "Adjust staffing during lunch, evenings, and weekends.",
    "Standardize coffee preparation and calibrate equipment.",
    "Add an order read-back process for customized milk requests.",
    "Increase restroom cleaning frequency and track checks.",
    "Maintain a comfortable, conversation-friendly music volume."
  ]
}
```

[IMAGE PLACEHOLDER 12 — TEXT RESPONSE VS STRUCTURED OUTPUT]  
*Idea: Show an unstructured paragraph on the left and a validated JSON/Pydantic object on the right. Highlight how predictable fields make downstream application integration easier.*

### 22. Treat the System Prompt as a dependency

One final improvement: avoid hardcoding a long system prompt inside the application function.

Instead, store it outside the business logic—in a configuration file, database, or prompt-management system—and load it when required.

For example:

```python
def get_system_prompt() -> str:
    # Load the prompt from a configuration source.
    # This is a simplified placeholder.
    return load_prompt("cafe_review_analysis")
```

This separation has several advantages:

- The business logic stays cleaner.
- Prompt changes can be managed independently.
- Teams can experiment with different prompt versions.
- Prompt updates may not require changes to the application code.

The prompt should be managed with the same care as other application dependencies: version it, test it, review changes, and control who can modify it.

[IMAGE PLACEHOLDER 13 — PROMPT AS A MANAGED DEPENDENCY]  
*Idea: Show an application loading a versioned system prompt from a configuration store or prompt-management service at runtime. Keep the prompt separate from application code.*

---

## Part 4 — Bring everything together

### 23. The final prompt

Let's combine the techniques into one system prompt.

```text
You are an experienced business analyst specializing in customer
experience.

You are helping the owner of a small independent café improve customer
satisfaction and business operations. Analyze the customer reviews and
identify actionable recommendations that can be implemented with
minimal cost and effort. Prioritize improvements that are likely to have
the greatest impact on customer satisfaction. Base your analysis only on
the information provided.

Examples:

Example 1:
Customer Review:
“The coffee tasted great, but the café was crowded.”

Expected Output:
Identify crowding as an operational issue. Do not invent a cause or
recommend a solution that is not supported by the review.

Example 2:
Customer Review:
“The staff were very friendly, but my order took 20 minutes.”

Expected Output:
Preserve the positive feedback about staff and identify order delays
as an area for improvement.

Constraints:
- Base your analysis only on the information provided.
- Do not make assumptions or invent facts.
- If there are no actionable items, return an empty list.
- Return at most five actionable recommendations.
- Prioritize recommendations by business impact.
- If there is insufficient information, explicitly state that instead
  of guessing.
- Keep the response concise and professional.

Output Format:
Return a structured response containing a JSON list of actionable
items. Do not include unrelated commentary.
```

And the user prompt supplies the reviews:

```text
Analyze the following customer reviews.

<customer_reviews>
{merged_reviews}
</customer_reviews>
```

This prompt brings together:

1. Role Prompting.
2. Context Setting.
3. Few-shot Prompting.
4. Constraints.
5. Delimiters.
6. Output Formatting.

The application can then use a structured schema to turn the response into a predictable Python object.

### 24. What should the final result look like?

For our ten café reviews, a useful set of recommendations could include:

- Adjust staffing during lunch, evenings, and weekends to address reported queues and delays.
- Standardize coffee preparation and review quality checks to address inconsistent or burnt coffee.
- Add an order read-back process and clear labelling for customized milk requests.
- Increase restroom cleaning frequency and track checks with a visible checklist.
- Set and monitor a comfortable music volume so customers can hold conversations.

Notice that these recommendations are tied to themes present in the reviews. The model should not invent operational data, claim that a change has already been implemented, or present an unsupported assumption as a fact.

[IMAGE PLACEHOLDER 14 — FINAL APPLICATION FLOW]  
*Idea: A complete architecture diagram: Customer Reviews → Application → Configurable LLM Provider → System + User Prompts → Structured Output → Application Logic / Dashboard. Show provider choices as interchangeable.*

---

## Conclusion: From understanding LLMs to building useful AI applications

Modern LLMs may appear magical, but they are built on decades of research in Artificial Intelligence, Machine Learning, Deep Learning, and the Transformer architecture.

Understanding the foundations helps us see what these models are—and what they are not. They generate text through next-token prediction, can produce incorrect or fabricated information, and benefit from carefully designed context and application-level safeguards.

We then moved from theory to practice. Using a café-review analysis example, we explored how to connect an application to OpenAI, Gemini, and Ollama, and how an abstraction layer such as LangChain can help keep business logic independent of the model provider.

Finally, we improved the application through Prompt Engineering:

- Separate system instructions from user input.
- Define the model's role.
- Provide relevant business context.
- Use examples to demonstrate the expected behavior.
- Set explicit constraints.
- Use delimiters to separate instructions and input.
- Specify the output format.
- Use advanced reasoning and tool-use patterns only when the task requires them.
- Prefer structured output when the application needs predictable data.
- Manage prompts as versioned application dependencies.

The central lesson is this:

**Building a useful Generative AI application is not just about choosing a powerful model. It is about combining the right model with clear instructions, relevant context, well-defined constraints, reliable output structures, and thoughtful application design.**

Prompt Engineering is an important foundation, but it is not the whole story. When an application needs access to private or frequently changing information, prompting alone is not enough. That's where approaches such as Retrieval-Augmented Generation (RAG), grounding, and context engineering become important.

In the next step of this journey, we'll explore how to build a Generative AI chatbot using LangChain and LangGraph, manage conversation memory, and introduce RAG so that applications can work with external knowledge more effectively.

---

## Quick reference: The journey at a glance

| Stage | What to understand or build |
|---|---|
| AI | Systems that perform tasks associated with human intelligence |
| Machine Learning | Learning patterns from data |
| Deep Learning | Neural networks with multiple hidden layers |
| Transformers | Architecture behind many modern LLMs |
| LLMs | Language models that generate text through token prediction |
| Provider integration | Connect an application to hosted or local models |
| Abstraction | Keep business logic separate from provider-specific code |
| Prompt Engineering | Define role, context, examples, constraints, delimiters, and output |
| Structured Output | Return predictable, application-friendly data |
| Context engineering and RAG | Bring relevant external information into the model's context |

## Further reading and implementation

- **OpenAI Platform:** https://platform.openai.com/
- **Google AI Studio:** https://aistudio.google.com/
- **Ollama:** https://ollama.com/
- **LangChain documentation:** https://python.langchain.com/
- **Pydantic documentation:** https://docs.pydantic.dev/

**Code repository:** [Add the GitHub repository link here]

*This article is intended as a conceptual and practical introduction. SDKs, model names, and provider capabilities evolve; check the relevant documentation before using code in a production application.*
