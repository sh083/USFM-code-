import re

with open('retrain_convnext_700.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Update train_single_model parameter
content = content.replace("log_fn, model_name='model', save_dir='checkpoints'):", "log_fn, model_name='model', save_dir='checkpoints', resume_path=None):")

# 2. Insert resume logic before the epoch loop
old_init = """    best_val_f1 = 0.0
    patience_counter = 0
    best_path = os.path.join(save_dir, f'{model_name}_best.pth')

    for epoch in range(config['num_epochs']):"""

new_init = """    best_val_f1 = 0.0
    patience_counter = 0
    start_epoch = 0
    best_path = os.path.join(save_dir, f'{model_name}_best.pth')

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt['epoch']
        best_val_f1 = ckpt['best_f1']
        log_fn(f"  --> Resume from {resume_path}, epoch {start_epoch}, best F1 {best_val_f1:.4f}")
        for _ in range(start_epoch):
            scheduler.step()

    for epoch in range(start_epoch, config['num_epochs']):"""

content = content.replace(old_init, new_init)

# 3. Update main() phase B call
old_main_call = """        convnext_model, convnext_f1 = train_single_model(
            convnext_model, train_loader, val_loader, convnext_config, device,
            log_print, model_name='convnext_base',
            save_dir=config['save_dir'])"""

new_main_call = """        # 自动寻找是否已有 checkpoint
        resume_pth = os.path.join(config['save_dir'], 'convnext_base_best.pth')
        if not os.path.exists(resume_pth):
            resume_pth = None

        convnext_model, convnext_f1 = train_single_model(
            convnext_model, train_loader, val_loader, convnext_config, device,
            log_print, model_name='convnext_base',
            save_dir=config['save_dir'],
            resume_path=resume_pth)"""

content = content.replace(old_main_call, new_main_call)

# 4. Make sure save_dir in main can be overridden
# The user wants to use heart_3class_v12_20260512_000456
old_save_dir = "'save_dir': f'checkpoints/heart_3class_v12_{timestamp}',"
new_save_dir = """'save_dir': 'checkpoints/heart_3class_v12_20260512_000456',  # 断点续训专用目录"""
content = content.replace(old_save_dir, new_save_dir)

with open('retrain_convnext_700.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Patch applied.")
