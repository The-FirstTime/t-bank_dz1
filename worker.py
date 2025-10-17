import logging
import os
import sys
import argparse
from importlib import import_module

import crypten
from config import config
sys.path.append("src")  # путь к mpc.py
from mpc import REGISTRY


logging.basicConfig(
    level=config.LOGLEVEL,
    stream=sys.stdout,
    format="%(asctime)s [%(levelname)s]: %(message)s",
)

def main():
    parser = argparse.ArgumentParser(prog="worker")
    parser.add_argument("--rank", type=int, required=True, help="Ранг процесса")
    parser.add_argument("--role", type=str, required=True, choices=["ttp", "worker1", "worker2"], help="Тип узла")

    subparsers = parser.add_subparsers(dest="task", required=True)
    subparsers.add_parser("call").add_argument("target", help="dotted path, напр. mpc:ttp")

    args = parser.parse_args()

    if args.role == "ttp":
        logging.info(" Запуск TTP...")
        crypten.mpc.provider.TTPServer()
        return

    # настройка среды для воркеров
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "29500")
    os.environ["WORLD_SIZE"] = os.getenv("WORLD_SIZE", "3")
    os.environ["RANK"] = str(args.rank)

    crypten.init()

    if args.task == "call":
        module_path, func_name = args.target.split(":")
        fn = getattr(import_module(module_path), func_name)
    else:
        fn = REGISTRY[args.task]

    logging.info(f"Запуск задачи '{args.task}' для роли {args.role} (rank={args.rank})")
    fn(role=args.role)

if __name__ == "__main__":
    main()
