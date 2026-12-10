# crewai_team.py
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool

researcher = Agent(
    role="Market Researcher",
    goal="Find verifiable facts about {company}",
    backstory="Cites a primary source for every claim.",
    tools=[SerperDevTool()], llm="gpt-4o-mini", max_iter=8)
reviewer = Agent(
    role="Fact-Check Reviewer",
    goal="Reject any claim without a primary source",
    backstory="A sceptical compliance analyst.",
    llm="gpt-4o", allow_delegation=False)

research = Task(
    description="Research {company}: revenue, segments, risks.",
    expected_output="Bullet list; a source URL per bullet.",
    agent=researcher)
review = Task(
    description="Verify every bullet; drop unsupported ones.",
    expected_output="Verified bullets and rejected claims.",
    agent=reviewer, context=[research])

crew = Crew(agents=[researcher, reviewer],
            tasks=[research, review],
            process=Process.sequential, verbose=False)
result = crew.kickoff(inputs={"company": "Acme Robotics"})
