import hydra
from omegaconf import DictConfig

@hydra.main(
    config_path="configs",
    config_name="config",  # 确保主配置文件是 config.yaml
    version_base="1.2",
)
def main(config: DictConfig):
    # 下面的代码根据您的截图，有一个小小的 bug，我一并帮您修复了
    # 它应该直接使用 config.task 来构造类名
    trainer_class_name = f"{config.experiment.task}Trainer"
    trainer_module = __import__("usdsgen.trainer", fromlist=[trainer_class_name])
    
    trainer = getattr(trainer_module, trainer_class_name)(config)

    if config.experiment.mode == "train":
        trainer.fit()
    elif config.mode == "test":
        trainer.test()
    else:
        raise ValueError(f"Invalid mode: {config.mode}")

if __name__ == "__main__":
    main()