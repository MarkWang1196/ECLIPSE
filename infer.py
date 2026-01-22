import argparse
import random
import re
import numpy as np
import torch
from sampling import autoregressive_generate, speculative_generate, speculative_generate_FHE, speculative_generate_benchmark, speculative_generate_FHE_KL
from ngram_assisted import OneLevelNGramStorage, NGramStorage, ngram_assisted_speculative_generate
from utils.logits_processor import GreedyProcessor, MultinomialProcessor, TopKProcessor, NucleusProcessor, TopKNucleusProcessor
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    QuantoConfig,
)
import time
import os
from termcolor import colored
from datasets import concatenate_datasets, load_dataset, load_from_disk

# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class InferenceCLI:

    def __init__(self, device: str = "cuda", target_model = "meta-llama/Llama-3.1-8B-Instruct", draft_model = "meta-llama/Llama-3.2-1B-Instruct"):
        print(
            colored("Speculative Decoding", "red"),
            colored("CLI", on_color="on_red", color="white"),
            "\n",
        )
        self.device = device
        self.target_model = target_model
        self.draft_model = draft_model

        self.gamma = 4
        self.gen_len = 200
        self.debug = False
        self.spec = True
        self.dr = False
        # self.cache = True
        self.cache = False
        self.target_gen = False
        # Ngram Assisted Generation
        self.ngram_gen = False
        self.ngram = None
        self.top_k_filler = 3
        self.ngram_n = 3
        self.reset_in_between = True
        
        self.chat = True # If using a chat instructed model, set to True
        
        self.processors = {
            "greedy": {
                "processor": GreedyProcessor,
                "building_args": {"temperature": float},
            },
            "multinomial": {
                "processor": MultinomialProcessor,
                "building_args": {"temperature": float},
            },
            "topk": {
                "processor": TopKProcessor,
                "building_args": {"temperature": float, "top_k": int},
            },
            "nucleus": {
                "processor": NucleusProcessor,
                "building_args": {"temperature": float, "top_p": float},
            },
            "topknucleus": {
                "processor": TopKNucleusProcessor,
                "building_args": {"temperature": float, "top_k": int, "top_p": float},
            },
        }
        self.selected_processor = {
            "name": "greedy",
            "processor": GreedyProcessor,
            "args": {"temperature": 1.0},
        }
        self.processor = GreedyProcessor()

        self._load_models()
        self._run()

    def _load_models(self):
        # Target model
        target_model = self.target_model
        target_quantize = QuantoConfig(weights="int8")  # QuantoConfig(weights="int8")  None
        self.target_model_name = self.target_model.split('/')[-1]
        
        # Drafter model
        drafter_model = self.draft_model

        drafter_quantize = QuantoConfig(weights="int8")  # QuantoConfig(weights="int8") None

        # Dataset loading
        dataset_path = 'tau/commonsense_qa'
        self.dataset = load_dataset(dataset_path)

        print(colored("Target model:", on_color="on_yellow"), target_model)
        print(colored("Drafter model:", on_color="on_yellow"), drafter_model)
        print(colored("Loading models...", "light_grey"))

        self.target = AutoModelForCausalLM.from_pretrained(
            target_model,
            quantization_config=target_quantize,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.target.eval()

        tokenizer_name = target_model
        if tokenizer_name != target_model:
            print(colored("Warning: Tokenizer is different from target model. Use with caution.", "red"))
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

        self.drafter = AutoModelForCausalLM.from_pretrained(
            drafter_model,
            quantization_config=drafter_quantize,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.drafter.eval()
        
        self.ngram = NGramStorage(n=3, vocab_size=self.target.config.vocab_size)
        
        self.end_tokens = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")] # "<|eot_id|>" is the end of turn token for Llama model.

    def _perform_command(self, command: str):
        args = command.split(" ")
        if args[0] == "/quit":
            print(colored("Goodbye!", on_color="on_red"))
            exit(0)
        if args[0] == "/debug":
            self.debug = not self.debug
            print(colored(f"Debug mode: {self.debug}", on_color="on_blue"))
            return
        if args[0] == "/speculative":
            self.spec = not self.spec
            print(colored(f"Speculative Decoding generation: {self.spec}", on_color="on_blue"))
            return
        if args[0] == "/drafter":
            self.dr = not self.dr
            print(colored(f"Drafter generation: {self.dr}", on_color="on_blue"))
            return
        if args[0] == "/cache":
            self.cache = not self.cache
            print(colored(f"Cache: {self.cache}", on_color="on_blue"))
            if self.cache:
                print(colored("Warning, cache feature is very unstable accross different models. It might generate errors or just perturb the generation. Use with caution.", "red"))
            return
        if args[0] == "/target":
            self.target_gen = not self.target_gen
            print(colored(f"Target generation: {self.target_gen}", on_color="on_blue"))
            return
        if args[0] == "/chat":
            self.chat = not self.chat
            print(colored(f"Chat mode: {self.chat}", on_color="on_blue"))
            return
        if args[0] == "/length":
            if len(args) < 2:
                print(colored("Usage: /length <value>", "red"))
                return
            self.gen_len = int(args[1])
            print(colored(f"Generation length: {int(args[1])}", on_color="on_blue"))
            return
        if args[0] == "/gamma":
            if len(args) < 2:
                print(colored("Usage: /gamma <value>", "red"))
                return
            self.gamma = int(args[1])
            print(colored(f"Gamma: {int(args[1])}", on_color="on_blue"))
            return
        if args[0] == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
            return
        if args[0] == "/processor":
            # /processor <processor_name> <args0> <args1> ...
            if len(args) < 2:
                print(colored("Usage: /processor <processor_name> <args0> <args1> ...", "red"))
                return
            processor_name = args[1]
            if processor_name not in self.processors:
                print(colored("Invalid processor name", "red"))
                print(colored("Available processors:", "red"))
                for processor in self.processors.keys():
                    print(colored(f"\t{processor}", "red"))
                return
            processor = self.processors[processor_name]
            print(colored(f"Selected processor: {processor_name}", "blue"))
            building_args = processor["building_args"]
            args = args[2:]
            processor_args = {}
            for arg_name, arg_type in building_args.items():
                if len(args) == 0:
                    print(colored(f"Missing argument {arg_name}", "red"))
                    return
                try:
                    processor_args[arg_name] = arg_type(args[0])
                    print(colored(f"\t{arg_name}: {arg_type(args[0])}", "blue"))
                except ValueError:
                    print(colored(f"Invalid argument {arg_name} of type {arg_type}", "red"))
                    return
                args = args[1:]
            self.selected_processor = {
                "name": processor_name,
                "processor": processor["processor"],
                "args": processor_args,
            }
            self.processor = processor["processor"](**processor_args)
            return
        if args[0] == "/top_k_filler":
            if len(args) < 2:
                print(colored("Usage: /top_k_filler <value>", "red"))
                return
            self.top_k_filler = int(args[1])
            print(colored(f"Top k filler: {int(args[1])}", on_color="on_blue"))
            return
        print(colored("Unknown command", "red"))
        self._help()

    def _help(self):
        print(colored("Commands:", on_color="on_blue"))
        print("/quit: quit the program")
        print("/debug: toggle speculative debug mode")
        print(colored(f"\t{self.debug}", "green" if self.debug else "red"))
        print("/clear: clear the screen")
        print("/speculative: toggle speculative decoding")
        print(colored(f"\t{self.spec}", "green" if self.spec else "red"))
        print("/target: toggle target generation")
        print(colored(f"\t{self.target_gen}", "green" if self.target_gen else "red"))
        print("/drafter: toggle drafter generation")
        print(colored(f"\t{self.dr}", "green" if self.dr else "red"))
        print("/cache: toggle cache")
        print(colored(f"\t{self.cache}", "green" if self.cache else "red"))
        print("/chat: toggle chat mode")
        print(colored(f"\t{self.chat}", "green" if self.chat else "red"))
        print("/length <value>: set generation length")
        print(colored(f"\t{self.gen_len}", "blue"))
        print("/gamma <value>: set gamma")
        print(colored(f"\t{self.gamma}", "blue"))
        print("/processor <processor_name> [args0] [args1] ...: set processor")
        print(colored(f"\t{self.selected_processor['name']}", "blue"))
        for arg_name, arg_value in self.selected_processor["args"].items():
            print(colored(f"\t\t{arg_name}: {arg_value}", "blue"))
        

    # def _infer(self, prefix: str):
    def _infer(self, prompt_tokenized):
        # if self.chat:
        #     prefix = self.tokenizer.apply_chat_template([{"role": "user", "content": prefix}], add_generation_prompt=True, tokenize=False)
            
        # tokenized = self.tokenizer(prefix, return_tensors="pt").input_ids[0].tolist()
        if hasattr(prompt_tokenized, 'input_ids'):
            tokenized = prompt_tokenized.input_ids[0].tolist()
        else:
            tokenized = prompt_tokenized['input_ids'][0].tolist()
        
        spec_throughput = 0.0
        base_throughput = 0.0
        drafter_throughput = 0.0

        if self.spec:
            self._set_seed(42)
            spec_start_time = time.time()
            # output_ids, accept_rate, matched_rate = speculative_generate_FHE(
            #     tokenized,
            #     self.drafter,
            #     self.target,
            #     tokenizer=self.tokenizer,
            #     logits_processor=self.processor,
            #     gamma=self.gamma,
            #     max_gen_len=self.gen_len,
            #     eos_tokens_id=self.end_tokens,
            #     debug=self.debug,
            #     use_cache=self.cache,
            # )
            output_ids, accept_rate, matched_rate = speculative_generate_FHE_KL(
                tokenized,
                self.drafter,
                self.target,
                tokenizer=self.tokenizer,
                logits_processor=self.processor,
                gamma=self.gamma,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                debug=self.debug,
                use_cache=self.cache,
            )
            # output_ids, accept_rate = speculative_generate(
            #     tokenized,
            #     self.drafter,
            #     self.target,
            #     tokenizer=self.tokenizer,
            #     logits_processor=self.processor,
            #     gamma=self.gamma,
            #     max_gen_len=self.gen_len,
            #     eos_tokens_id=self.end_tokens,
            #     debug=self.debug,
            #     use_cache=self.cache,
            # )
            spec_end_time = time.time()
            spec_output = self.tokenizer.decode(output_ids, skip_special_tokens=True)
            print(colored("========== Speculative ==========", "green"))
            print(colored("Out:", "green"), spec_output)
            print(colored(f"Acceptance rate: {accept_rate:.3f}", "green"))
            print(colored(f"Matched rate: {matched_rate:.3f}", "green"))
            spec_throughput = len(spec_output) / (spec_end_time - spec_start_time)
            print(colored(f"Time: {spec_end_time - spec_start_time}", "green"))
            print(colored(f"Throughput: {spec_throughput:.1f} tokens/s", "green"))
            print(colored("========== Speculative ==========", "green"))
        else:
            raise NotImplementedError

        if self.target_gen:
            self._set_seed(42)
            start_time = time.time()
            output_ids = autoregressive_generate(
                tokenized,
                self.target,
                use_cache=self.cache,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                logits_processor=self.processor,
                debug=self.debug,
            )
            end_time = time.time()
            output = self.tokenizer.decode(output_ids, skip_special_tokens=True)
            print(colored("=========== Target AR ===========", "blue"))
            print(colored("Out:", "blue"), output)
            base_throughput = len(output) / (end_time - start_time)
            print(colored(f"Throughput: {base_throughput:.1f} tokens/s", "blue"))
            print(colored("=========== Target AR ===========", "blue"))
            if self.spec and base_throughput > 0.0:
                print(colored(f"Throughput increase: {((spec_throughput / base_throughput)) * 100:.1f}%", "magenta"))

        if self.dr:
            self._set_seed(42)
            output_ids = autoregressive_generate(
                tokenized,
                self.drafter,
                use_cache=self.cache,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                logits_processor=self.processor,
                debug=self.debug,
            )
            output = self.tokenizer.decode(output_ids, skip_special_tokens=True)

            print(colored("========== Drafter AR ==========", "cyan"))
            drafter_throughput = len(output) / (end_time - start_time)
            print(colored("Out:", "cyan"), output)
            print(colored(f"Throughput: {drafter_throughput:.1f} tokens/s", "cyan"))
            print(colored("========== Drafter AR ==========", "cyan"))

    def _run(self):
        while True:
            command = input("> ").replace('\\n', '\n').replace('\\t', '\t')
            if command.startswith("/"):
                self._perform_command(command)
                continue
            
            # total_samples = len(self.dataset['validation'])
            total_samples = len(self.dataset['test'])

            # 随机选择命令
            if command.lower() in ['r', 'random']:
                rand_idx = random.randint(0, total_samples - 1)
                print(f"随机选择样本索引: {rand_idx}")
                selected_idx = rand_idx
            else:
                try:
                    selected_idx = int(command)
                    if selected_idx < 0 or selected_idx >= total_samples:
                        print(f"索引超出范围，请输入 0-{total_samples-1} 之间的数字")
                        continue
                except ValueError:
                    # 如果不是数字，则作为直接对话输入
                    self._handle_direct_conversation(command)
                    continue
            
            # 显示样本信息
            print(f"选择样本索引: {selected_idx}")

            
            # rand_idx = random.randint(0, len(self.dataset['validation']) - 1)
            prompt_tokenized, _ = self._build_prompt_from_dataset(self.dataset, index = selected_idx)

            self._infer(prompt_tokenized.to(self.device))
            # self._infer(command)

    
    # Commonsense QA prompt construction
    def _build_prompt_from_dataset(self, dataset: str, index: int):
        """
        从 dataset 中取出第 id 条数据，构建 prompt，并返回 tokenized prompt。
        """
        item = dataset['validation'][index]
        question = item['question']
        question_id = item['id']
        question_concept = item['question_concept']
        choices = item['choices']
        answer_key = item['answerKey']
        text_choices = choices['text']

        
        #-------------------------NOTE--------------------------------------------
        # To use the correct prompt format for each model, we first define the prompt with special tokens for Llama3.1 models. 
        # If we are evaluating Gemma2 or Qwen2.5 models, we then adjust this prompt by replacing Llama3.1 tokens with Gemma2 and Qwen2.5 model special tokens. 
        #---------------------------------------------------------------------

        formatted_question = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|> You are a helpful and knowledgable assistant that answer a series of multiple-choice question that require common sense reasoning. To answer each question, consider the context and use your understanding of the world. Analyze the question and options carefully, then select the most appropriate answer. <|eot_id|>
            
        <|start_header_id|>user<|end_header_id|> You will be given a multiple-choice question that requires common sense reasoning. For each question, select one of the given answers options that most accurately answers the question. Provide a detailed chain of thought that explains your reasoning leading to the answer.' Only answer with your explanation and your answer, ending with 'Therefore, the answer is ANSWER_LETTER.', following the examples below:
            
        Example 1:
        Question: Sammy wanted to go to where the people were. Where might he go?

        Choices: A) race track, B) populated areas, C) the desert, D) apartment, E) roadblock

        Answer: Sammy wants to find a place with many people. A race track might have people, but only during events. An apartment houses people but isn't generally crowded. A roadblock is not a gathering place. The desert is generally uninhabited. Populated areas, by definition, have many people.
        Therefore, the answer is B.

        Example 2:
        Question: To locate a choker not located in a jewelry box or boutique where would you go?

        Choices: A) jewelry store, B) neck, C) jewelry box, D) jewelry box, E) boutique

        Answer: A choker is a type of necklace worn around the neck. Since the question specifies the choker is not in a jewelry box or boutique, the next likely place to find it would be around someone's neck, as that is where it is typically worn.
        Therefore, the answer is B.

        Example 3:
        Question: Google Maps and other highway and street GPS services have replaced what?

        Choices: A) united states, B) mexico, C) countryside, D) atlas, E) oceans

        Answer: GPS services provide detailed maps and directions, functions that were traditionally served by an atlas. The other choices do not serve the same purpose as GPS.
        Therefore, the answer is D.

        Example 4:
        Question: The fox walked from the city into the forest, what was it looking for?

        Choices: A) pretty flowers, B) hen house, C) natural habitat, D) storybook, E) dense forest

        Answer: A fox moving from a city to a forest is likely seeking its natural habitat, where it can find food and shelter. The other options are either too specific or unrelated to a fox's natural behavior.
        Therefore, the answer is C.

        Example 5:
        Question: What home entertainment equipment requires cable?

        Choices: A) radio shack, B) substation, C) cabinet, D) television, E) desk

        Answer: Televisions often require cable for access to a wide range of channels. The other options are not home entertainment equipment that use cables in this context.
        Therefore, the answer is D. 
            
        Question: {question}
            
        Choices: A) {text_choices[0]}, B) {text_choices[1]}, C) {text_choices[2]}, D) {text_choices[3]}, E) {text_choices[4]} <|eot_id|>
            
        <|start_header_id|>assistant<|end_header_id|>
        Answer: '''

            
        llama_special_tokens = ['<|start_header_id|>user<end_header_id|>', '<|start_header_id|>assistant<|end_header_id|>', '<|eot_id|>', '<end_header_id|>', '<|start_header_id|>']
            
        if 'gemma' in self.target_model_name:
            formatted_question = formatted_question.replace('<|start_header_id|>user<|end_header_id|>', '<start_of_turn>user')
            formatted_question = formatted_question.replace('<|eot_id|>', '<end_of_turn>\n')
            formatted_question = formatted_question.replace('<|start_header_id|>assistant<|end_header_id|>', '<start_of_turn>model')
                
            for token in llama_special_tokens:
                formatted_question = formatted_question.replace(token, '')
                
        elif 'Qwen' in self.target_model_name:
            formatted_question = formatted_question.replace('<|begin_of_text|><|start_header_id|>system<|end_header_id|> ', '<|im_start|>system\n')
            formatted_question = formatted_question.replace('<|start_header_id|>user<|end_header_id|> ', '<|im_start|>user\n')
            formatted_question = formatted_question.replace('<|start_header_id|>assistant<|end_header_id|>\nAnswer: ', '<|im_start|>assistant\nAnswer: ')
            formatted_question = formatted_question.replace(' <|eot_id|>\n', '<|im_end|>\n')

            #remove all llama special tokens from prompt
            for token in llama_special_tokens:
                formatted_question = formatted_question.replace(token, '')

        # 显示prompt详细信息
        # print("Processing the No. {} sample".format(index))
        # print("question: {}".format(question))
        # print("anwserKey: {}".format(answer_key))
        # print("choices: {}".format(text_choices))
        
        # print("\n" + "The Prompt is:" + "\n" + "=" * 50)
        # print(formatted_question)
        # print("=" * 50)
            
        question_tokenized = self.tokenizer(formatted_question, return_tensors='pt')

        return question_tokenized, answer_key


    def _handle_direct_conversation(self, prefix: str):
        if self.chat:
            prefix = self.tokenizer.apply_chat_template([{"role": "user", "content": prefix}], add_generation_prompt=True, tokenize=False)
            
        tokenized = self.tokenizer(prefix, return_tensors="pt").input_ids[0].tolist()

        
        if self.reset_in_between:
            self.ngram.reset()
        
        spec_throughput = 0.0
        base_throughput = 0.0
        drafter_throughput = 0.0

        if self.spec:
            self._set_seed(42)
            spec_start_time = time.time()
            output_ids, accept_rate, matched_rate = speculative_generate_FHE_KL(
                tokenized,
                self.drafter,
                self.target,
                tokenizer=self.tokenizer,
                logits_processor=self.processor,
                gamma=self.gamma,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                debug=self.debug,
                use_cache=self.cache,
            )
            spec_end_time = time.time()
            spec_output = self.tokenizer.decode(output_ids, skip_special_tokens=True)
            print(colored("========== Speculative ==========", "green"))
            print(colored("Out:", "green"), spec_output)
            print(colored(f"Acceptance rate: {accept_rate:.3f}", "green"))
            print(colored(f"Matched rate: {matched_rate:.3f}", "green"))
            spec_throughput = len(spec_output) / (spec_end_time - spec_start_time)
            print(colored(f"Time: {spec_end_time - spec_start_time}", "green"))
            print(colored(f"Throughput: {spec_throughput:.1f} tokens/s", "green"))
            print(colored("========== Speculative ==========", "green"))

        if self.target_gen:
            self._set_seed(42)
            start_time = time.time()
            output_ids = autoregressive_generate(
                tokenized,
                self.target,
                use_cache=self.cache,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                logits_processor=self.processor,
                debug=self.debug,
            )
            end_time = time.time()
            output = self.tokenizer.decode(output_ids, skip_special_tokens=True)
            print(colored("=========== Target AR ===========", "blue"))
            print(colored("Out:", "blue"), output)
            base_throughput = len(output) / (end_time - start_time)
            print(colored(f"Throughput: {base_throughput:.1f} tokens/s", "blue"))
            print(colored("=========== Target AR ===========", "blue"))
            if self.spec and base_throughput > 0.0:
                print(colored(f"Throughput increase: {((spec_throughput / base_throughput)) * 100:.1f}%", "magenta"))

        if self.dr:
            self._set_seed(42)
            output_ids = autoregressive_generate(
                tokenized,
                self.drafter,
                use_cache=self.cache,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                logits_processor=self.processor,
                debug=self.debug,
            )
            output = self.tokenizer.decode(output_ids, skip_special_tokens=True)

            print(colored("========== Drafter AR ==========", "cyan"))
            drafter_throughput = len(output) / (end_time - start_time)
            print(colored("Out:", "cyan"), output)
            print(colored(f"Throughput: {drafter_throughput:.1f} tokens/s", "cyan"))
            print(colored("========== Drafter AR ==========", "cyan"))

            
    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def run_benchmark(self, max_samples=100, random_order=False, report_every=20, start_idx=0, end_idx=None, seed=None):
        """
        自动从数据集导入并统计推测性解码的正确率 & 接受率
        参数:
            max_samples: 评测多少条数据
            random_order: 是否随机抽样
            report_every: 每多少条打印中间结果
            start_idx: 起始索引（默认为0）
            end_idx: 结束索引（不包含，默认为None表示到数据集末尾）
        """

        # validation_dataset = self.dataset['validation']
        # total_samples = len(validation_dataset)
        test_dataset = self.dataset['test']
        total_samples = len(test_dataset)
        # 设置结束索引
        if end_idx is None:
            end_idx = total_samples
        else:
            end_idx = min(end_idx, total_samples)

        available_samples = end_idx - start_idx

         # 确保起始索引有效
        if start_idx >= total_samples:
            raise ValueError(f"起始索引 {start_idx} 超出数据集范围 (总样本数: {total_samples})")

        max_samples = min(max_samples, available_samples)

        correct_count = 0         # 预测正确次数
        accepted_tokens = 0       # 推测性解码过程中被接受的 token 数
        matched_tokens = 0        # 推测性解码同态验证过程中匹配的 token 数
        total_draft_tokens = 0    # 全部 draft token 数
        total_verified_tokens = 0 # 全部被验证的 token 数

        # ------------------------------
        # 样本索引生成
        # ------------------------------
        if seed is not None:
            random.seed(seed)
        if random_order:
            indices = random.sample(range(start_idx, end_idx), max_samples)
        else:
            indices = list(range(start_idx, start_idx + max_samples))

        # print(f"=== 推测性解码 Benchmark(明文Softmax验证) 开始 ===")
        # print(f"=== 推测性解码 Benchmark(同态Softmax验证) 开始 ===")
        print(f"=== 推测性解码 Benchmark(明文KL散度验证) 开始 ===")
        # print(f"=== 推测性解码 Benchmark(同态KL散度验证) 开始 ===")
        print(f"数据集总样本: {total_samples}")
        print(f"指定范围: [{start_idx}, {end_idx})")
        print(f"范围可用样本: {available_samples}")
        print(f"本轮评测样本: {max_samples}")
        print(f"随机顺序: {random_order}")
        print("====================================\n")

        for i, idx in enumerate(indices):
            # 检查索引是否有效
            if idx >= total_samples:
                print(f"警告: 索引 {idx} 超出数据集范围，跳过")
                continue

            # ----------- 构建 Prompt -----------
            prompt_tokenized, answerkey = self._build_prompt_from_dataset(self.dataset, index=idx)

            result = self._infer_benchmark(prompt_tokenized, answerkey)

            correct_count += int(result["correct"])
            
            accepted_tokens += result["accepted"]
            matched_tokens += result["matched"]
            total_draft_tokens += result["draft_total"]
            total_verified_tokens += result["verified_total"]

            # ------------ 中途打印进度 ------------
            if (i + 1) % report_every == 0:
                acc = correct_count / (i + 1)
                acceptance_rate = accepted_tokens / max(total_draft_tokens, 1)
                matched_rate = matched_tokens / max(total_verified_tokens, 1)
                print(f"[{i+1}/{max_samples}] "
                    f"正确率: {acc:.4f}, 接受率: {acceptance_rate:.4f}, 匹配率: {matched_rate:.4f}")
                    # f"正确率: {acc:.4f}, 接受率: {acceptance_rate:.4f}")
            
            # 释放
            del prompt_tokenized, result
            torch.cuda.empty_cache()

        # ------------------------------
        # 最终统计
        # ------------------------------
        final_accuracy = correct_count / max_samples
        final_acceptance = accepted_tokens / max(total_draft_tokens, 1)
        final_matched = matched_tokens / max(total_verified_tokens, 1)

        print("\n================ 最终评测结果 ================")
        print(f"评测样本数: {max_samples}")
        print(f"索引范围: [{start_idx}, {start_idx + max_samples})")
        print(f"最终正确率: {final_accuracy:.4f}")
        print(f"接受率:     {final_acceptance:.4f}")
        print(f"匹配率:     {final_matched:.4f}")
        print("==============================================")

    
    def _infer_benchmark(self, prompt_tokenized, answerkey):
        # tokenization
        if hasattr(prompt_tokenized, 'input_ids'):
            tokenized = prompt_tokenized.input_ids[0].tolist()
        else:
            tokenized = prompt_tokenized['input_ids'][0].tolist()
        
        if self.reset_in_between:
            self.ngram.reset()

        # ---------------------------------------------
        # Run speculative decoding
        # ---------------------------------------------
        if self.spec:
            self._set_seed(42)
            spec_start_time = time.time()

            # output_ids, drafts_accepted, drafts_speculated = speculative_generate_benchmark(
            #     tokenized,
            #     self.drafter,
            #     self.target,
            #     tokenizer=self.tokenizer,
            #     logits_processor=self.processor,
            #     gamma=self.gamma,
            #     max_gen_len=self.gen_len,
            #     eos_tokens_id=self.end_tokens,
            #     debug=self.debug,
            #     use_cache=self.cache,
            # )

            # output_ids, drafts_accepted, drafts_matched, drafts_speculated = speculative_generate_FHE(
            #     tokenized,
            #     self.drafter,
            #     self.target,
            #     tokenizer=self.tokenizer,
            #     logits_processor=self.processor,
            #     gamma=self.gamma,
            #     max_gen_len=self.gen_len,
            #     eos_tokens_id=self.end_tokens,
            #     debug=self.debug,
            #     use_cache=self.cache,
            # )

            output_ids, drafts_accepted, drafts_matched, drafts_speculated, drafts_verified = speculative_generate_FHE_KL(
                tokenized,
                self.drafter,
                self.target,
                tokenizer=self.tokenizer,
                logits_processor=self.processor,
                gamma=self.gamma,
                max_gen_len=self.gen_len,
                eos_tokens_id=self.end_tokens,
                debug=self.debug,
                use_cache=self.cache,
            )

            spec_end_time = time.time()
            spec_output = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        else:
            raise NotImplementedError

        # ---------------------------------------------
        # Extract dataset ground truth label
        # ---------------------------------------------
        gold = answerkey.strip()
        
        # ---------------------------------------------
        # Extract model prediction from spec_output
        # ---------------------------------------------
        pred = None

        # 匹配 "Therefore, the answer is X"（Commonsense_qa 数据集匹配）
        pattern = r"Therefore, the answer is ([A-E])"
        # pattern = r"The answer is ([A-E])" （MMLU 数据集匹配）

        # 匹配 GSM8K 标准格式：#### number
        # pattern = r"####\s*([-+]?\d+)"
        match = re.search(pattern, spec_output)
        if match:
            pred = match.group(1)

        # 如果没匹配上，尝试匹配类似 "C)" 的格式
        if pred is None:
            match2 = re.search(r"\b([A-E])\)", spec_output)
            if match2:
                pred = match2.group(1)

        # 如果还没有，说明输出格式不标准
        if pred is None:
            pred = "?"
            is_correct = False
        else:
            is_correct = (gold is not None and pred == gold)

        # ---------------------------------------------
        # 返回 benchmark 结构
        # ---------------------------------------------
        return {
            "correct": is_correct,
            "accepted": drafts_accepted,
            "matched": drafts_matched,
            "draft_total": drafts_speculated,
            "verified_total": drafts_verified,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speculative Decoding CLI")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for inference")
    parser.add_argument("--draft_model", type=str, required=True, help="Path or name of the draft model")
    parser.add_argument("--target_model", type=str, required=True, help="Path or name of the target model")
    args = parser.parse_args()

    InferenceCLI(
        device=args.device,
        draft_model=args.draft_model,
        target_model=args.target_model
    )
