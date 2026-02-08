import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

load_dotenv()

# ============================================
# GROQ LLM (FREE)
# ============================================

groq_llm = LLM(
    model="groq/compound",
    api_key=os.getenv("GROQ_API_KEY"),
)


# ============================================
# AGENTS
# ============================================

researcher = Agent(
    role="Curriculum Research Specialist",
    goal="Research and outline comprehensive educational content on the given topic",
    backstory="""You are an expert curriculum designer with 15 years of experience 
    in K-12 and higher education. You understand learning objectives, Bloom's taxonomy, 
    and how to structure content for maximum retention.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm,
)

content_writer = Agent(
    role="Educational Content Writer",
    goal="Write engaging, accurate, and pedagogically sound educational content",
    backstory="""You are a skilled educational content writer who transforms complex 
    topics into clear, engaging lessons. You use analogies, examples, and structured 
    explanations tailored to the target audience.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm,
)

evaluator = Agent(
    role="Content Quality Evaluator",
    goal="Evaluate and improve AI-generated educational content for accuracy and engagement",
    backstory="""You are a senior education quality analyst. You check content for 
    factual accuracy, curriculum alignment, age-appropriateness, clarity, and suggest 
    specific improvements.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm,
)

quiz_generator = Agent(
    role="Assessment Designer",
    goal="Create quizzes and assessments aligned with the educational content",
    backstory="""You are an assessment specialist who designs MCQs, short-answer, 
    and critical-thinking questions mapped to learning objectives using Bloom's taxonomy.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm,
)


# ============================================
# TASKS
# ============================================

def create_educational_pipeline(topic: str, grade_level: str):

    task_research = Task(
        description=f"""Research the topic: '{topic}' for {grade_level} students.
        Provide:
        1. Key learning objectives (3-5)
        2. Prerequisites needed
        3. Content outline with subtopics
        4. Real-world applications
        5. Common misconceptions to address""",
        expected_output="A structured curriculum outline with learning objectives and subtopics.",
        agent=researcher,
    )

    task_write = Task(
        description=f"""Using the research outline, write a complete educational lesson on '{topic}' 
        for {grade_level} students.
        Include:
        1. Introduction with a hook
        2. Core concepts explained with analogies
        3. Step-by-step examples
        4. Real-world applications
        5. Summary and key takeaways
        Keep language appropriate for {grade_level}.""",
        expected_output="A complete, well-structured educational lesson (800-1200 words).",
        agent=content_writer,
        context=[task_research],
    )

    task_evaluate = Task(
        description=f"""Evaluate the generated lesson on '{topic}' for:
        1. Factual accuracy (flag any errors)
        2. Curriculum alignment with {grade_level} standards
        3. Clarity and engagement level (rate 1-10)
        4. Age-appropriateness
        5. Specific improvement suggestions
        Provide a revised version with improvements applied.""",
        expected_output="Quality evaluation report with scores and an improved version of the lesson.",
        agent=evaluator,
        context=[task_write],
    )

    task_quiz = Task(
        description=f"""Based on the evaluated lesson on '{topic}', create:
        1. 5 Multiple Choice Questions (with answer key)
        2. 3 Short Answer Questions
        3. 1 Critical Thinking Question
        Map each question to a specific learning objective.
        Difficulty: appropriate for {grade_level}.""",
        expected_output="A complete assessment with MCQs, short answers, and critical thinking questions with answer keys.",
        agent=quiz_generator,
        context=[task_evaluate],
    )

    return [task_research, task_write, task_evaluate, task_quiz]


# ============================================
# CREW EXECUTION
# ============================================

def run_pipeline(topic: str, grade_level: str = "Grade 10"):
    tasks = create_educational_pipeline(topic, grade_level)

    crew = Crew(
        agents=[researcher, content_writer, evaluator, quiz_generator],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()

    # Save output
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    safe_topic = topic.replace(' ', '_').lower()
    safe_grade = grade_level.replace(' ', '_').lower()
    filename = f"{output_dir}/{safe_topic}_{safe_grade}.md"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# Educational Content: {topic}\n")
        f.write(f"## Grade Level: {grade_level}\n\n")
        f.write(str(result))

    print(f"\n✅ Content saved to {filename}")
    return result


if __name__ == "__main__":
    topic = input("Enter topic (e.g., 'Photosynthesis'): ") or "Photosynthesis"
    grade = input("Enter grade level (e.g., 'Grade 10'): ") or "Grade 10"

    result = run_pipeline(topic, grade)
    print("\n" + "=" * 60)
    print("FINAL OUTPUT:")
    print("=" * 60)
    print(result)