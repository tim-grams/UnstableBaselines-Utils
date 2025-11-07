import argparse
import json, os, random
import textarena as ta
import pandas as pd


# Set fixed opponents if you want to run games with specific models. Otherwise, the script randomly samples models from MODELS.
# E.g., FIXED_OPPONENTS = {"meta-llama/llama-3.3-70b-instruct": "default", "qwen/qwen-3.5-70b-instruct": "default"}
FIXED_OPPONENTS = {"x-ai/grok-4-fast": "default", "meta-llama/llama-3.3-70b-instruct": "default"}
MODELS = {
    "meta-llama/llama-3.3-70b-instruct": "default",
    "openai/gpt-5": "default",
    "anthropic/claude-haiku-4.5": "default",
    "x-ai/grok-4-fast": "default",
}

# Utils
TEMPLATES = {
    "default": lambda obs: f"{obs}"
}


# Main function
def generate(name: str, env_name: str, num_players: int, num_games: int, path: str):
    if not os.path.exists(path): os.makedirs(path)
    file = os.path.join(path, name + ".jsonl"); 
    if not os.path.exists(file): game = 0
    else: game = int(pd.read_json(file, lines=True)["game_idx"].max() + 1); num_games += game
    print(f"Generated {game}/{num_games} games")
    while game < num_games:
        env = ta.make(env_name)
        agents = {idx: ta.agents.OpenRouterAgent(model_name=random.choice(list(MODELS.keys())) if not FIXED_OPPONENTS else list(FIXED_OPPONENTS.keys())[idx]) for idx in range(num_players)}
        env.reset(num_players=len(agents)); step = 0
        done = False; trajectores = []
        while not done:
            player_id, observation = env.get_observation()
            prompt = TEMPLATES[MODELS[agents[player_id].model_name] if not FIXED_OPPONENTS else FIXED_OPPONENTS[agents[player_id].model_name]](observation)
            response = agents[player_id](prompt)
            done, _ = env.step(action=response)
            trajectores.append({    
                "env_name": env_name,
                "game_idx": game,
                "player_id": player_id,
                "player_name": agents[player_id].model_name,
                "template": MODELS[agents[player_id].model_name] if not FIXED_OPPONENTS else FIXED_OPPONENTS[agents[player_id].model_name],
                "opponent_names": {pid: agents[pid].model_name for pid in agents.keys()},
                "turn": step,
                "observation": observation,
                "response": response
            })
            step += 1
        rewards, game_info = env.close()
        for step in trajectores: 
            step["game_rewards"] = rewards; step["finish_reason"] = game_info[step["player_id"]]["reason"]
            with open(file, "a") as f: f.write(json.dumps(step) + "\n")
        print(f"Saved trajectories to {file}"); game += 1
        print(f"Generated {game}/{num_games} games")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate datasets from SimpleTak environment.")
    parser.add_argument("--name", type=str, default="ConnectFour", help="The name of the dataset.")
    parser.add_argument("--num-players", type=int, default=2, help="Number of players in the game.")
    parser.add_argument("--env", type=str, default='ConnectFour-v0-train', help="The environment to generate datasets from.")
    parser.add_argument("--num-games", type=int, default=2, help="Number of games to generate.")
    parser.add_argument("--path", type=str, default="outputs/datasets", help="Path to save the generated dataset.")
    args = parser.parse_args()
    generate(args.name, args.env, args.num_players, args.num_games, args.path)
