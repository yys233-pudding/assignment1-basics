import torch


def save_checkpoint(model, optimizer, iteration, out):
    """
    Saves the model and optimizer state to a checkpoint file.
    """
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, out)

def load_checkpoint(src, model, optimizer):
    """
    Loads the model and optimizer state from a checkpoint file.
    Returns the iteration number at which the checkpoint was saved.
    """
    checkpoint = torch.load(src, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']