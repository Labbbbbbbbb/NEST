import unittest

import numpy as np
import torch

from verl import DataProto
from tapo.conversation import (
    drop_all_fail_groups,
    pack_conversation_tensors,
    pack_tapo_conversations,
)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{msg['role']}>{msg['content']}" for msg in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 40 + 2 for ch in text]


class ConversationPackingTest(unittest.TestCase):
    def test_assistant_tokens_are_masked_and_user_tokens_are_not(self):
        tokenizer = FakeTokenizer()
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "obs1"},
            {"role": "assistant", "content": "act1"},
            {"role": "user", "content": "obs2"},
            {"role": "assistant", "content": "act2"},
        ]
        packed = pack_conversation_tensors(tokenizer, messages, max_length=4096, pad_token_id=0)
        self.assertIsNotNone(packed)
        self.assertGreater(sum(packed["response_mask"]), 0)
        self.assertLess(sum(packed["response_mask"]), len(packed["response_ids"]))
        # The second user observation sits inside the response span and must stay untrained.
        user_ids = tokenizer.encode("<user>obs2")
        response_text_ids = packed["response_ids"]
        found = False
        for start in range(len(response_text_ids) - len(user_ids) + 1):
            if response_text_ids[start:start + len(user_ids)] == user_ids:
                self.assertEqual(sum(packed["response_mask"][start:start + len(user_ids)]), 0)
                found = True
                break
        self.assertTrue(found)

    def test_overlong_conversation_is_dropped(self):
        tokenizer = FakeTokenizer()
        messages = [
            {"role": "user", "content": "obs"},
            {"role": "assistant", "content": "x" * 20},
        ]
        self.assertIsNone(pack_conversation_tensors(tokenizer, messages, max_length=8, pad_token_id=0))

    def test_pack_batch_keeps_one_row_per_trajectory(self):
        tokenizer = FakeTokenizer()
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
        ]
        batch = DataProto.from_dict(
            tensors={
                "responses": torch.ones(2, 2, dtype=torch.long),
                "input_ids": torch.ones(2, 3, dtype=torch.long),
                "attention_mask": torch.ones(2, 3),
            },
            non_tensors={
                "traj_uid": np.array(["t0", "t0"], dtype=object),
                "uid": np.array(["g0", "g0"], dtype=object),
                "tapo_success": np.array([1.0, 1.0], dtype=object),
                "tapo_messages": np.array([messages, messages], dtype=object),
                "tapo_overlong": np.array([False, False], dtype=object),
                "data_source": np.array(["text", "text"], dtype=object),
            },
        )
        packed, metrics = pack_tapo_conversations(batch, tokenizer, max_length=4096)
        self.assertEqual(len(packed), 1)
        self.assertEqual(metrics["tapo/packed_trajectories"], 1.0)
        self.assertIn("loss_mask", packed.batch)
        self.assertEqual(packed.batch["loss_mask"].shape[-1], packed.batch["input_ids"].shape[-1])

    def test_drop_all_fail_groups(self):
        batch = DataProto.from_dict(
            tensors={"input_ids": torch.ones(4, 2, dtype=torch.long)},
            non_tensors={
                "uid": np.array(["fail", "fail", "mix", "mix"], dtype=object),
                "tapo_success": np.array([0.0, 0.0, 1.0, 0.0], dtype=object),
            },
        )
        filtered, dropped = drop_all_fail_groups(batch)
        self.assertEqual(dropped, 2)
        self.assertEqual(len(filtered), 2)
        self.assertTrue(all(uid == "mix" for uid in filtered.non_tensor_batch["uid"]))


if __name__ == "__main__":
    unittest.main()
