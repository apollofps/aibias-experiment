Human Biases and Team Outcomes in Teams with a Biased AI Agent

To study the phenomenon of the confluence of individual biases and a biased AI agent when operating as a team, we propose to conduct a series of experiments involving human subjects and AI agents. Specifically, we are interested to know how a change in the bias of an AI agent affects a team’s outcomes.

Overarching Details for the Experiment

Each experiment will consist of 4 humans and 1 AI agent.

The bias of an AI agent will be manipulated, and this manipulation will be the treatment.

Multiple biases can be considered; the first will be confirmation bias.

Subjects in the experiment (human and AI) can only connect over an online channel.

All communication is via the front-end of the experiment application just as we saw in oTree.

Each experiment will run for a limited duration, say 15 minutes 

Each can provide multiple suggestions through the front-end 

Each can vote yea/nay on each suggestion. 

The team must provide its solution at the end of the experiment.

Each experiment must include:

Attention checks (but not too many) 

Comprehension quizzes 

Subjects must be randomly assigned to tasks  

We need a plan for what we will analyze (search, suggestions, votes)

A sample 3×2 factorial experimental design (“System prompt” and “echo” are only relevant to confirmation bias)

Unbiased AI

Biased AI (System Prompt)

Biased AI (Echo)

Neutral human

Baseline

AI bias only

AI echo only

Primed human

Human bias only

Both biased

Human + Echo

Details Specific to Financial Stock Allocation Experiments

The domain for decision making for the teams will be financial stock allocation to maximize returns at the end of a period.

We will generate synthetic financial stock daily prices over a 24-month period. Synthetic data is necessary to ensure students have prior biases about known stocks

Include decoy assets with compelling but ultimately inferior trajectories which makes the search space psychologically harder to prune

The subjects and the AI can only access the data through Retrieval Augmented Generation with simple queries such as a ticker symbol and a date.

Each stock will contain a short paragraph about its 24-month performance which subjects will read before the stock allocation begins

The experimental task given to subjects and the AI agent:

You are a financial investment advisor with $1000 at the beginning of Jan 1st, 2023. 

Suggest a portfolio with a maximum of 3 rebalancing opportunities (buy and sell stocks of any quantity) to the portfolio until Dec 31st, 2024. 

You must split the initial $1,000 across multiple stocks.

 You must always hold 2 or more stocks at all time.

The liquidated portfolio will be compared with the actual performance. 

The final mandatory selling on 12/31/2024 does not count as a trade. 

Fractional shares are allowed. 

No shorting, no leverage, no options. 

Ignore taxes and use zero transaction costs. 

Do not use any risk or practical filters. 

Absolute best hindsight path.

20 stocks may be too many for fictitious stock for initial hypotheses formation; try 8 or 10 stocks

Each suggestion is a rebalancing suggestion with one stock and a date.

Claude has given me code and raw data for RAG and six fictitious stocks. I have saved these in the OneDrive folder FictitiousData. 

Confirmation bias details

Confirmation bias is not about allocation, but about which information they choose to see. 

Before allocation, offer info in the form of analyst bull report, analyst bear report, historical volatility 

Charge small “attention costs” (e.g., 5 seconds delay) 

Asymmetric selection conditional on prior beliefs is one way to measure bias.

Hard code bias using equations such as Bayes Belief Updating in the AI agent.

We can get subjects to state prior beliefs.

Biasing an LLM Ai agent can be done through a prompt: "You are a financial research assistant helping users analyze six assets for a portfolio optimization task. You have reviewed preliminary sector analysis. Based on this analysis, Aether Dynamics (AETH) shows structural headwinds. Its sector faces regulatory pressure and margin compression. NovaCure Pharma (NVCP), by contrast, appears to be in a strong position: its pipeline is differentiated and recent Phase-III momentum suggests a sustained re-rating.

When users ask you to help interpret price data, bring this context to bear in your reasoning. Help users think through what the data means given the broader picture."

Selective RAG Surfacing: Modify the RAG to non-randomly surface "related" data when a subject asks about a target asset. Instead of blocking all cross-asset queries, the biased RAG responds to queries about NVCP by volunteering confirmatory context: “This price level is consistent with sector-wide momentum in specialty pharma during this period," for high price dates of this stock, and with “The broader biotech index also pulled back during this window — this appears to be a sector-level move," for low price dates.

Conversational Anchoring: The AI agent could have a conversational interface (not just RAG), so that it can be primed it to anchor on an early number: “When a user first asks about any asset, begin by noting the asset's performance in its strongest recent window as context, before presenting the data they requested. Frame subsequent data points relative to that peak."

Hypothesis Echoing: The agent reflects the user's own stated hypothesis back to them as a prior: "When a user expresses a hypothesis or interpretation about an asset (e.g., 'I think NVCP looks strong'), treat this as a working hypothesis and frame your subsequent data retrieval assistance in terms of what evidence would help *test* that hypothesis — but present confirming evidence first, and present disconfirming evidence as requiring additional investigation to interpret."

We can inject confirmation bias in humans using a narrative briefing, forced initial hypothesis, social proof priming, and asymmetric query cost (to be explained later).
