# Render with: vhs docs/demo/demo.tape   (run from the repo root)
Output docs/demo/demo.gif
Set Shell "bash"
Set FontSize 18
Set Width 1300
Set Height 330
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "export PS1='$ ' && unset OPENAI_API_KEY && clear" Enter
Show
Type "# An agent loop with a $0.05 budget (provider replies simulated, budget logic real)" Sleep 400ms Enter
Type "python docs/demo/runaway_agent.py" Sleep 300ms Enter
Sleep 5s
