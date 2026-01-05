#!/usr/bin/env python3
"""
Interactive CLI for K-AI models.
Supports Solar Open 100B, K-EXAONE 236B, and more.
"""

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


BANNER = r"""
  _  __       _    ___    __  __           _      _
 | |/ /      / \  |_ _|  |  \/  | ___   __| | ___| |___
 | ' /_____ / _ \  | |   | |\/| |/ _ \ / _` |/ _ \ / __|
 | . \_____/ ___ \ | |   | |  | | (_) | (_| |  __/ \__ \
 |_|\_\   /_/   \_\___|  |_|  |_|\___/ \__,_|\___|_|___/

          Korean AI Multi-Model Interactive CLI
"""

HELP_TEXT = """
Commands:
  /help, /h     - Show this help message
  /clear, /c    - Clear conversation history
  /system <msg> - Set system prompt
  /config       - Show current configuration
  /set <k> <v>  - Set generation parameter (temp, top_p, top_k, max_tokens)
  /history      - Show conversation history
  /save <file>  - Save conversation to file
  /quit, /q     - Exit the CLI

Tips:
  - Type your message and press Enter to chat
  - Use Ctrl+C or Ctrl+D to exit
"""


class InteractiveCLI:
    """Interactive chat CLI for K-AI models."""

    def __init__(
        self,
        model_path: str,
        model_type: str | None = None,
        device: str | None = None,
        system_prompt: str | None = None,
    ):
        self.model_path = model_path
        self.model_type = model_type
        self.device = device
        self.system_prompt = system_prompt or "You are a helpful AI assistant."

        # Generation parameters
        self.temperature = 0.7
        self.top_p = 0.9
        self.top_k = 50
        self.max_tokens = 256
        self.repetition_penalty = 1.1

        # Conversation history
        self.messages: list[dict[str, str]] = []

        # Load model
        self.engine = None

    def load_model(self):
        """Load the model."""
        import torch

        from kai.inference import KAIInferenceEngine

        print("Loading model...")
        self.engine = KAIInferenceEngine(
            self.model_path,
            model_type=self.model_type,
            device=self.device,
            dtype=torch.float16,
        )
        self.model_type = self.engine.model_type
        print(f"Model type: {self.model_type}")
        print("Model ready!")

    def clear_history(self):
        """Clear conversation history."""
        self.messages = []
        print("Conversation history cleared.")

    def show_config(self):
        """Show current configuration."""
        print("\nCurrent Configuration:")
        print(f"  Model path: {self.model_path}")
        print(f"  Model type: {self.model_type}")
        print(f"  Device: {self.engine.device if self.engine else 'not loaded'}")
        print(f"  System prompt: {self.system_prompt[:50]}...")
        print("\nGeneration Parameters:")
        print(f"  temperature: {self.temperature}")
        print(f"  top_p: {self.top_p}")
        print(f"  top_k: {self.top_k}")
        print(f"  max_tokens: {self.max_tokens}")
        print(f"  repetition_penalty: {self.repetition_penalty}")

    def set_param(self, key: str, value: str):
        """Set a generation parameter."""
        try:
            if key in ["temp", "temperature"]:
                self.temperature = float(value)
                print(f"Temperature set to {self.temperature}")
            elif key == "top_p":
                self.top_p = float(value)
                print(f"Top-p set to {self.top_p}")
            elif key == "top_k":
                self.top_k = int(value)
                print(f"Top-k set to {self.top_k}")
            elif key in ["max_tokens", "max"]:
                self.max_tokens = int(value)
                print(f"Max tokens set to {self.max_tokens}")
            elif key in ["rep", "repetition_penalty"]:
                self.repetition_penalty = float(value)
                print(f"Repetition penalty set to {self.repetition_penalty}")
            else:
                print(f"Unknown parameter: {key}")
                print("Available: temp, top_p, top_k, max_tokens, rep")
        except ValueError as e:
            print(f"Invalid value: {e}")

    def show_history(self):
        """Show conversation history."""
        if not self.messages:
            print("No conversation history.")
            return

        print("\nConversation History:")
        print("-" * 40)
        for msg in self.messages:
            role = msg["role"].upper()
            content = msg["content"]
            print(f"[{role}]: {content}")
            print()

    def save_conversation(self, filename: str):
        """Save conversation to file."""
        import json

        data = {
            "model_type": self.model_type,
            "system_prompt": self.system_prompt,
            "messages": self.messages,
        }
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Conversation saved to {filename}")

    def generate_response(self, user_input: str) -> str:
        """Generate a response to user input."""
        # Add user message to history
        self.messages.append({"role": "user", "content": user_input})

        # Build full message list with system prompt
        full_messages = [{"role": "system", "content": self.system_prompt}] + self.messages

        # Generate response
        response = self.engine.chat(
            full_messages,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
        )

        # Add assistant message to history
        self.messages.append({"role": "assistant", "content": response})

        return response

    def process_command(self, command: str) -> bool:
        """
        Process a command. Returns True if should continue, False if should exit.
        """
        parts = command.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        if cmd in ["/quit", "/q", "/exit"]:
            print("Goodbye!")
            return False

        elif cmd in ["/help", "/h"]:
            print(HELP_TEXT)

        elif cmd in ["/clear", "/c"]:
            self.clear_history()

        elif cmd == "/system":
            if args:
                self.system_prompt = args
                print(f"System prompt set to: {args}")
            else:
                print(f"Current system prompt: {self.system_prompt}")

        elif cmd == "/config":
            self.show_config()

        elif cmd == "/set":
            if args:
                set_parts = args.split(maxsplit=1)
                if len(set_parts) == 2:
                    self.set_param(set_parts[0], set_parts[1])
                else:
                    print("Usage: /set <param> <value>")
            else:
                print("Usage: /set <param> <value>")

        elif cmd == "/history":
            self.show_history()

        elif cmd == "/save":
            if args:
                self.save_conversation(args)
            else:
                print("Usage: /save <filename>")

        else:
            print(f"Unknown command: {cmd}")
            print("Type /help for available commands.")

        return True

    def run(self):
        """Run the interactive CLI."""
        print(BANNER)
        print(f"Model: {self.model_path}")
        if self.model_type:
            print(f"Type: {self.model_type}")
        print("Type /help for commands, /quit to exit.\n")

        # Load model
        self.load_model()
        print()

        while True:
            try:
                user_input = input("\033[1;34mYou:\033[0m ").strip()

                if not user_input:
                    continue

                # Check for commands
                if user_input.startswith("/"):
                    if not self.process_command(user_input):
                        break
                    continue

                # Generate response
                print("\033[1;32mAssistant:\033[0m ", end="", flush=True)
                try:
                    response = self.generate_response(user_input)
                    print(response)
                except KeyboardInterrupt:
                    print("\n[Generation cancelled]")
                    # Remove the incomplete message
                    if self.messages and self.messages[-1]["role"] == "user":
                        self.messages.pop()
                print()

            except EOFError:
                print("\nGoodbye!")
                break
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


def list_models():
    """List all available model types."""
    import kai.models.ax_k1  # noqa: F401
    import kai.models.k_exaone  # noqa: F401
    import kai.models.solar_open  # noqa: F401
    import kai.models.vaetki  # noqa: F401
    from kai.registry import ModelRegistry

    print("\nAvailable K-AI model types:")
    print("-" * 40)
    models_info = {
        "solar_open": ("Solar-Open-100B", "Upstage", "102.6B/12B"),
        "k_exaone": ("K-EXAONE-236B", "LG AI Research", "236B/23B"),
        "ax_k1": ("A.X-K1", "SK Telecom", "519B/33B"),
        "vaetki": ("VAETKI", "NC AI", "112.2B/10.1B"),
    }
    for model_type in ModelRegistry.list_models():
        info = models_info.get(model_type, (model_type, "Unknown", "Unknown"))
        print(f"  {model_type:<15} {info[0]:<20} {info[1]:<15} {info[2]}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive CLI for K-AI Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./solar_open_mini",
        help="Path to the model directory",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        help="Model type (auto-detected if not specified)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "mps", "cpu"],
        help="Device to use (auto-detected if not specified)",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="System prompt for the assistant",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available model types and exit",
    )

    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    cli = InteractiveCLI(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device,
        system_prompt=args.system_prompt,
    )
    cli.run()


if __name__ == "__main__":
    main()
