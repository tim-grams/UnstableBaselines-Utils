import argparse
import json, os
import textarena as ta
from unstable.utils.templates import apply_template, extract_action_and_format_feedback


NAME = "DontSayIt"
AGENTS = {
    0: ta.agents.OpenRouterAgent(model_name="meta-llama/Llama-3.3-70B-Instruct"),
    1: ta.agents.OpenRouterAgent(model_name="meta-llama/Llama-3.3-70B-Instruct")
}
ENV = 'DontSayIt-v0-train'
PATH = "output/datasets"
CHAT_TEMPLATE = "llama-instruct-zs"


def generate(num_steps: int):
    if not os.path.exists(PATH): os.makedirs(PATH)
    file = os.path.join(PATH, NAME + ".jsonl")
    steps_generated = 0
    while steps_generated < num_steps:
        env = ta.make(ENV)
        env.reset(num_players=len(AGENTS))
        done = False
        trajectores = {player_id: [] for player_id in AGENTS.keys()}
        while not done:
            player_id, observation = env.get_observation()
            prompt = apply_template(CHAT_TEMPLATE, observation)
            response = AGENTS[player_id](prompt)
            action, _ = extract_action_and_format_feedback(response)
            done, _ = env.step(action=action)
            trajectores[player_id].append({
                "observation": observation,
                "response": response,
                "action": action,
                "model": AGENTS[player_id].model_name
            })
            steps_generated += 1
            print(f"Generated {steps_generated}/{num_steps} steps")
        rewards, game_info = env.close()
        print("Game over. Rewards:", rewards)
        print("Game info:", game_info)
        for player_id in AGENTS.keys():
            for step in trajectores[player_id]: 
                step["success"] = rewards[player_id]; step["reason"] = game_info[player_id]["reason"]
                with open(file, "a") as f: f.write(json.dumps(step) + "\n")
        print(f"Saved trajectories to {file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate datasets from SimpleTak environment.")
    parser.add_argument("--num-steps", type=int, default=20, help="Number of steps to generate.")
    args = parser.parse_args()
    generate(args.num_steps)
